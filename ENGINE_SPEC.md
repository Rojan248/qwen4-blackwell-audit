# ENGINE_SPEC.md — Phase 0 Profiling & Architecture Audit (`Qwen4-35B-A3B` on RTX 5060 Laptop 8 GB)

**Target Hardware & OS:** Acer Predator Helios Neo 16S · Intel Core Ultra 7 255HX (8 P-cores / 12 E-cores, AVX2 + AVX-VNNI, no AVX-512) · 32 GB DDR5 (`31,001 MiB` usable) · NVIDIA GeForce RTX 5060 Laptop GPU (`sm_120`, `8,151 MiB` VRAM) · PCIe 5.0 x8 (`22.3 GB/s` H2D measured) · NVMe SSD · Ubuntu 26.04.1 LTS · CUDA `13.5` · Driver `620.73.04`.

**Engine & Model Baseline:** Patched `jesdga95/basalt` (`v0.7.3`, `qwen4exp` only, `sm_120`) + `cvec_joint_kernel` (`msuiche/qwen4-cyber` `qwen4-perlayer-glp.gguf`, 39 layers × 8,192-d projective GLP steering) serving `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt` (`--kv nvfp4 --max-context 65536 --ple-io direct --vision dynamic`).

---

## 1. Baseline Benchmarks (GLP Steering Active)

Measured via [`bench_baseline.py`](bench_baseline.py) against `http://127.0.0.1:8080/v1/chat/completions` (`cached_tokens=0` on all runs) and Basalt server logs:

| Context Target | Prompt Tokens | Prefill (tok/s) | Wall Decode (tok/s) | API `predicted_ms` Decode (tok/s) | Draft Acc / `dl` | Expert Hit Rate | PCIe Miss Share | VRAM Used |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **1K** | 1,457 | 1,881.46 (`774.4 ms`) | 55.4 | 104.65 (`324.9 ms`, 34 tok) | 20% / `1.8` | 80.6% | 0.0% | 7,150 MiB |
| **8K** | 11,484 | 2,917.61 (`3,936.1 ms`) | 52.1 | 98.44 (`345.4 ms`, 34 tok) | 33% / `1.4` | 83.8% | 0.0% | 7,110 MiB |
| **32K** | 46,564 | 3,159.75 (`14,736.6 ms`) | 65.3 | 123.28 (`275.8 ms`, 34 tok) | 67% / `2.0` | 82.9% | 0.0% | 7,110 MiB |

- **Host RAM after 32K run (`free -m`)**: `22,020 MiB` used / `31,001 MiB` total (`8,980 MiB` available, `1,296 MiB` swap used).
- **PCIe Link Telemetry (`nvidia-smi`)**:
  - Idle: Gen `1` x `8`, `180 MHz` core / `405 MHz` mem, `3.51 W`.
  - Active generation: **Gen `5` x `8` confirmed active** (no downclocking), `1,897–2,655 MHz` core, `11,851 MHz` mem, `57.5–73.1 W`.
- **Standalone 32-token CLI decode (`--tokens 1..16 --max-new 32`)**:
  - Decode: `40.20 tok/s` (`795.9 ms` for 32 tokens); Prefill: `56.85 tok/s` (`263.9 ms`, TTFT `3,963.6 ms`).
  - CPU pool (`19` workers + host): **`9.276 ms/round`** (`gate/up 6.356 ms`, `down 3.300 ms`, `28.6 GB/s`).
  - Adaptive tier: `537` experts swapped into VRAM (`0.691 ms/round`); `pcie experts: 0.00` distinct experts/layer over PCIe (`share 141/256`).

---

## 2. `.basalt` Binary Parser Schema (`BASALTMF` v2)

Defined in `basalt/include/basalt/core/model_format.hpp` and `model_file.hpp`:

- **Header (`[0, 64 KiB)`, little-endian)**:
  - `FileHeader` (64 bytes): `magic[8] = "BASALTMF"`, `uint32 version = 2`, `uint32 n_sections`, `uint64 file_bytes`, `uint8 reserved[40]`.
  - `n_sections × SectionEntry` (128 bytes each): `char name[64]` (NUL-padded), `uint64 offset` (2 MiB aligned, `kSectionAlign = 2 << 20`), `uint64 bytes`, `uint8 sha256[32]`, `uint8 reserved[16]`.
- **Parsed Sections of `Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt`** (`20` sections, `26,504,945,146 B` = `24.68 GiB`):

| Section | File Offset | Size (MiB) | Contents |
| --- | ---: | ---: | --- |
| `tokenizer/*` | `0x0000200000`–`0x0000e00000` | 12.62 | `merges.txt`, `token_type.json`, `tokenizer.json`, `vocab.json` |
| `dense` / `dense.index` | `0x0001400000` / `0x0009200000` | 124.15 / 0.06 | Non-expert dense tensors + `# dense index v3` |
| `gguf` | `0x0009400000` | 11,501.89 | `token_embd.weight` (`Q8_0`, `[2048, 248320]`, `515.3 MiB`) + `per_layer_token_embd.weight` (`IQ4_NL`, `[128, 160003584]`, `10.73 GiB`) |
| `mtp/*` | `0x02d8200000`–`0x02e8600000` | 258.31 | `mtp/dense`, `mtp/dense.index`, `mtp/experts` (`216.0 MiB`), `mtp/draft_vocab` |
| `vision/*` | `0x02e8800000`–`0x031e600000` | 876.36 | `vision/mmproj` (`861.0 MiB`), `vision/text_vocab` (`15.36 MiB`) |
| `dense_i8` | `0x031f600000` | 1,355.06 | INT8 dense projection weights |
| `dflash2` | `0x0374200000` | 524.02 | DFlash 2 block drafter safetensors |
| `head_i8` | `0x0395000000` | 485.95 | INT8 LM head bit-planes |
| `hc_fp8` | `0x03b3600000` | 337.35 | 4-stream hyper-connection FP8/HC8 matrices (`BASALTH8`) |
| `experts.layout` / `experts` | `0x03c8800000` / `0x03c8a00000` | 0.27 / 9,749.97 | Mixed-rate STQ `PAIR1` blobs (`STQ_P1_N36..N56`, `40` layers × `256` experts, `top-8`, `ff_dim=512`) |
| `meta` | `0x062a000000` | 29.09 | JSON: `gguf_kv` (`qwen4exp`, `40` layers, `n_embd=2048`, `16` Q / `2` KV heads) + `tensors` |

---

## 3. VRAM Breakdown & Kernel/IO Audit

- **VRAM Breakdown (`7,150 MiB / 8,151 MiB` total at idle server)**:
  - **Resident Expert Cache**: `3,845` slots = `3,829 MB` (`3.57 GiB`, ~37.5% of 10,240 experts, pre-filled from `qwen4exp-40x256.prof`).
  - **Fixed Non-Expert Weights**: `dense_i8` (`1,355 MiB`) + `head_i8` (`486 MiB`) + `dense` (`124 MiB`) + `hc_fp8` + first `8,192` embd rows (`17 MiB`).
  - **Drafter (`dflash2`)**: `206.6 MiB` (`2.6 MiB` lane 0 + `204.0 MiB` lane 1 + selector rows; `242.5 MiB` codebooks in pinned RAM).
  - **KV Cache (`nvfp4`)**: `0.06 GiB` slot (`65,536` ctx), `0.1/0.5 GiB` elastic pool on `cuda0`.
  - **Vision (`--vision dynamic`)**: `0 MiB` standing VRAM (`864 MiB` in pinned RAM; borrows up to `3.53 GiB` of expert cache on image read).
  - **VRAM Reserve**: `544 MiB` default (`~1,001 MiB` total free headroom).
- **`cvec_joint_kernel` Invocation (`decode/layer_run.cpp:559-569`, `prefill/layer.cpp:173`, `decode/verify/record_moe.cpp:286,289`)**:
  - For layers `0..38`, `cvec_apply(..., write=true)` fuses the pending `gr_write` (`R += block_out * 2 * sigmoid(inject2 / hc)`) with the 8,192-wide projection `h ← h - α (h · d) d`, but still writes `R` to global memory before the next layer's `fused_gr` read; layer `39` runs `gr_write` and `cvec_apply` as separate kernels.
- **Expert Streaming & PLE `O_DIRECT` Scheduling**:
  - **PLE (`src/platform/direct_file.cpp`, `src/ngram/ple_reader.cpp`)**: Blocking `pread` threadpool (`O_RDONLY | O_DIRECT`) feeding an 8-way set-associative row cache (`1M` rows, `90 B/row`, `256` max in-flight 4 KiB reads).
  - **Expert Misses (`src/models/qwen4exp/decode/expert_dispatch.cpp`)**: `ExpertTier::bus_by_rows` + `dm_init` leaves **`pcie=0.0%`** during single-request decode on mixed-rate STQ v8 packs; **100% of cache misses** fall back to the 19-thread AVX2 CPU pool (`9.276 ms/round`).
- **Nsight Systems 32-Token Trace (`qwen4_32tok.sqlite`)**:
  - **CUDA Memcpy/Memset**: `90.6%` H2D (`463.3 ms`, `6,950` ops, `9,521 MB` incl. load), `5.1%` memset (`25.9 ms`), `4.1%` D2H (`20.9 ms`, `607` ops, `240.7 MB`), `0.2%` D2D (`1.07 ms`).
  - **Top GPU Kernels**: `cutlass_80_tensorop_s16816gemm_f16_64x64_32x6_tn_align8` (`26.8%`), `exl3_dequant_kernel<0,36>` (`18.4%`), `<0,38>` (`11.5%`), `q8_planes_kernel` (`8.8%`), `<0,46>` (`7.0%`), `<0,48>` (`4.7%`), `prefill::i8::gemm_kernel` (`4.5%`), `cvec_joint_kernel` (`0.2%`, `39` calls, `5.65 µs` avg).

---

## 4. Top 3 Concrete Speedup Opportunities (Path A: Patched `basalt`)

1. **Enable Mixed-Rate STQ v8 PCIe 5.0 x8 Miss Staging & P-Core Pinning**: Replace `dm_init`'s uniform `blob_bytes` check with max-stride staging from `experts.layout` and re-enable `dm_stage_places()` on solo decode behind `--pcie-miss-share` (~`0.60`), overlapping `22.3 GB/s` PCIe H2D transfers (`~44.8 µs/expert`) with `--pool-workers 7` pinned strictly to the 8 Lion Cove P-cores (eliminating E-core barrier stragglers in the `9.276 ms/round` CPU pool).
2. **Reclaim ~0.6–1.0 GiB Fixed VRAM for Hot STQ Experts**: Port shared solo CUDA graph workspaces (`Basalt-Ada` PR #2), conditional `544 MiB` reserve removal (`16fb383`), curated 106K `Q4_0` draft head + `Q4_0`/MXFP4 DFlash 2, and unidirectional `--adapt-swaps 12..16` (no D2H writeback of immutable RAM experts). Each `1.0 GiB` reclaimed adds ~`1,075` hot STQ experts in GDDR7.
3. **Fused STQ `PAIR1` `cp.async` + Epilogue GLP Fusion + `io_uring` PLE**: Cherry-pick upstream PR #2441 (band-pair `cp.async` for `exl3_dequant_kernel`), fuse `cvec_joint_kernel` into the 4-HC fold epilogue (removing `39` launches/tok + global `R` round-trips), and replace `DirectFile`'s `pread` threadpool with `liburing` (`QD=256`, registered bounce buffers) for cold NVMe PLE reads.
