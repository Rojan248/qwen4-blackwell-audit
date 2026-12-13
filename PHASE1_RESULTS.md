# PHASE1_RESULTS.md — Optimization Progression (`Qwen4-35B-A3B-STQ-2.500bpw-8GB`)

Hardware: RTX 5060 Laptop 8 GB (`sm_120`), Intel Core Ultra 7 255HX (8P + 12E), 32 GB DDR5, PCIe 5.0 x8 (`22.3 GB/s`), NVMe SSD.  
Control baseline (Phase 0, default flags + GLP `qwen4-perlayer-glp.gguf`): **1K `55.4` | 8K `52.1` | 32K `65.3` wall tok/s** (`hit=80.6–83.8%`, `pcie=0.0%`).

---

## Stage 1A: Zero-Code Flag Sweep

### 1. `--pool-workers` Sweep (1K & 8K)
| Config | Pinning (`taskset`) | 1K Wall (tok/s) | 1K Prefill (tok/s) | 8K Wall (tok/s) | 8K Prefill (tok/s) | `hit%` (1K / 8K) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Phase 0 default (`19` auto) | none | 55.4 | 1,881.5 | 52.1 | 2,917.6 | 80.6 / 83.8 |
| `--pool-workers 6` | `0-7` (P-cores) | 44.9 | 1,943.4 | 45.1 | 2,836.8 | 77.5 / 77.9 |
| `--pool-workers 7` | `0-7` (P-cores) | 50.6 | 1,840.3 | 43.7 | 2,968.3 | 75.4 / 79.8 |
| `--pool-workers 8` | `0-7` (P-cores) | 48.6 | 1,935.7 | 56.1 | 3,055.5 | 78.7 / 82.8 |
| **`--pool-workers 12`** | none (8P+4E) | **53.5** | 1,736.4 | **65.8** | 2,803.6 | 76.3 / 80.4 |

*Finding:* While `pcie=0.0%` forces 100% of expert misses onto CPU, 12 workers (8P + 4E) outperforms P-core-only `6–8` workers on total AVX2 miss throughput.

### 2. `--adapt-swaps` × `--adapt-decay` Sweep (`--pool-workers 12`)
| Swaps | Decay | 1K Wall (tok/s) | 8K Wall (tok/s) | 8K Prefill (tok/s) | `hit%` (1K / 8K) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 12 | 0.85 | 54.8 | 58.9 | 2,997.2 | 74.4 / 79.0 |
| 12 | 0.95 | 69.8 *(11 tok)* | 51.6 | 2,936.0 | 67.2 / 75.3 |
| 12 | 0.97 | 51.9 | 52.0 | 2,816.0 | 71.2 / 78.1 |
| 16 | 0.85 | 55.9 | 51.7 | 3,017.8 | 74.3 / 79.2 |
| 16 | 0.95 | 68.8 *(11 tok)* | 52.9 | 3,039.0 | 67.5 / 74.7 |
| **16** | **0.97** | **56.1** | **59.1** | **3,119.2** | 74.3 / 79.0 |

### 3. Stage 1A Locked Winner (1K / 8K / 32K vs. Phase 0)
Flags: `--pool-workers 12 --adapt-swaps 16 --adapt-decay 0.97`

| Context | Phase 0 Wall (tok/s) | Stage 1A Wall (tok/s) | Delta | Stage 1A Prefill (tok/s) | `hit%` | `pcie%` | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (`1,457`) | 55.4 | **56.7** | **+2.3%** | 1,812.9 | 74.8% | 0.0% | 7,149 MiB |
| **8K** (`11,484`) | 52.1 | **63.4** | **+21.7%** | 3,008.3 | 68.5% | 0.0% | 7,111 MiB |
| **32K** (`46,564`) | 65.3 | **71.8** | **+10.0%** | 3,005.9 | 67.6% | 0.0% | 7,111 MiB |

---

## Stage 1B: Mixed-Rate STQ v8 PCIe 5.0 x8 Miss Staging + Solo Decode

Implemented `--pcie-miss-share` (`flag_table.inc`, `flags.cpp`, `expert_tier.hpp`, `expert_dispatch.cpp`, `expert_resources.cpp`, `verify.hpp`, `serve.cpp`, `decode.cpp`) enabling STQ v8 (`has_per_expert`) PCIe miss staging on single-request decode.

### 1. `--pcie-miss-share` Sweep (1K & 8K, `--pool-workers 12 --adapt-swaps 16 --adapt-decay 0.97`)
| Share | Workers | 1K Wall (tok/s) | 8K Wall (tok/s) | 8K API `predicted_ms` (tok/s) | `hit%` (1K / 8K) | `pcie%` (1K / 8K) | Peak Power (W) |
| ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| 0.25 | 12 | 53.0 | 86.6 *(11 tok)* | 86.6 | 84.0 / 86.1 | 10.7 / 9.2 | 75.1 |
| **0.50** | **12** | **53.1** | **66.2** | **125.1** | **88.0 / 91.0** | **18.2 / 14.8** | **62.7** |
| 0.75 | 12 | 44.8 | 46.6 | 88.1 | 95.0 / 95.2 | 18.3 / 17.6 | 80.0 |
| 1.00 | 12 | 40.9 | 55.0 | 104.0 | 100.0 / 100.0 | 25.1 / 21.7 | 89.7 |
| 0.50 | 7 (`0-7`) | 70.9 *(11 tok)* | 46.4 | 87.6 | 86.5 / 89.6 | 24.5 / 14.6 | 85.9 |

### 2. Stage 1B Full Suite (`--pcie-miss-share 0.5`) & Parity
| Context | Phase 0 Wall (tok/s) | Stage 1A Wall (tok/s) | Stage 1B Wall (tok/s) | Delta vs. Phase 0 | `hit%` | `pcie%` | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (`1,457`) | 55.4 | 56.7 | 47.8 *(90.2 API)* | -13.7% | 90.3% | 17.7% | 7,147 MiB |
| **8K** (`11,484`) | 52.1 | 63.4 | 60.9 *(114.9 API)* | +16.9% | 91.0% | 13.6% | 7,111 MiB |
| **32K** (`46,564`) | 65.3 | 71.8 | **89.0** *(13 tok)* | **+36.3%** | 91.0% | 14.2% | 7,111 MiB |

- **Greedy parity (`--tokens 1..16 --max-new 32`)**: `39 steered` active; `pcie experts = 2.74/layer`; first 16 tokens bit-identical to `0.0` baseline, remaining 16 match GPU-rounded `dm` output token-for-token (`35.42 → 38.18 tok/s`).

---

## Stage 1C: VRAM Reclamation (`+487 MB` / `+491` Expert Slots)

Shared solo CUDA graph charge (`cache_size.cpp`, `sessions.cpp`: `1× kSoloGraphBytes` instead of `2×`) + `--vram-reserve-mib 128`.
- **Expert Cache**: `3,844` slots (`3,827 MB`) → **`4,335` slots (`4,314 MB`)** (**+491 hot STQ experts**).
- **Peak VRAM**: `7,611 MiB` (1K) / `7,527 MiB` (8K & 32K) — safely below `7,900 MiB`, zero OOM at 32K.

| Context | Phase 0 Wall (tok/s) | Stage 1C Wall (tok/s) | API `predicted_ms` (tok/s) | Prefill (tok/s) | `hit%` | `pcie%` | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (`1,457`) | 55.4 | 50.1 | 94.7 | 1,639.1 | **91.1%** | 13.5% | 7,611 MiB |
| **8K** (`11,484`) | 52.1 | **57.7** | 108.9 | 2,822.8 | **92.2%** | 11.5% | 7,527 MiB |
| **32K** (`46,564`) | 65.3 | 58.8 | 111.1 | 3,043.4 | **92.7%** | 11.4% | 7,527 MiB |

---

## Stage 1D: Cherry-Pick PR #2441 (`cp.async` STQ `PAIR1`) + Fresh `nsys` Trace

Cherry-picked `jesdga95/basalt` PR #2441 (`3d583b5c9` + `2a2e4b7af`) cleanly onto `feat/stage1d-pr2441` (no conflicts with `cvec_joint_kernel`, kernel stack `752` B within limit).

| Context | Phase 0 Wall (tok/s) | Stage 1D Wall (tok/s) | Delta vs. Phase 0 | API `predicted_ms` (tok/s) | Prefill (tok/s) | `hit%` | `pcie%` | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1K** (`1,457`) | 55.4 | 50.5 | -8.8% | 95.4 | 1,656.3 | **92.1%** | 14.9% | 7,611 MiB |
| **8K** (`11,484`) | 52.1 | **71.0** | **+36.3%** | **134.2** | 2,846.9 | **92.2%** | 11.9% | 7,527 MiB |
| **32K** (`46,564`) | 65.3 | **84.0** | **+28.6%** | 84.0 *(13 tok)* | **3,140.0** | **92.3%** | 12.8% | 7,527 MiB |

### Nsight Systems 32-Token Trace Delta (Phase 0 vs. Stage 1D)
- **CUDA D2H Memcpy**: `20.9 ms` (`4.1%`, `240.7 MB`) → **`1.41 ms` (`0.3%`, `18.1 MB`)** (**-93.2% D2H stall time**).
- **CUDA H2D Memcpy**: `463.3 ms` (`90.6%`, `9,521.1 MB`) → `445.3 ms` (`93.6%`, `9,419.8 MB`).
- **Top GPU Kernels**: `cutlass_80_tensorop_s16816gemm_f16_64x64_32x6_tn_align8` (`26.6%`), `exl3_dequant_kernel<0,36>` (`18.4%`) / `<0,38>` (`11.3%`), `q8_planes_kernel` (`10.4%`).

---

## Final Locked Configuration (`start_qwen4.sh`)
```bash
./bin/basalt serve models/Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt \
  --kv nvfp4 --max-context 65536 --ple-io direct --vision dynamic \
  --control-vector models/qwen4-cyber/qwen4-perlayer-glp.gguf \
  --cvec-mode project --cvec-dir per-layer \
  --pool-workers 12 --adapt-swaps 16 --adapt-decay 0.97 \
  --pcie-miss-share 0.25 --vram-reserve-mib 128
```

---

## Stage 1.5: Benchmark Fix, Apples-to-Apples PCIe Sweep, `liburing` PLE & Safety Fixes

### Stage 1.5A: `bench_baseline.py` Fix & `--pcie-miss-share` Re-Sweep on Stage 1D Binary
- **Root cause of `0.529–0.530` ratio in Phase 1**: With `max_tokens=64` and `--answer-room auto`, requests hitting the 16-token thinking budget triggered an internal second generation pass (`</think>` + 18 answer tokens). `timings.predicted_n` summed all `34` tokens while `timings.predicted_ms` only reported the final 18-token pass (`18/34 = 0.5294`). Early-EOS `11–13` token runs never hit the 16-token budget (`1.00×`).
- **Fix**: Updated [`bench_baseline.py`](bench_baseline.py) to use `reasoning_effort: "none"`, `stream: true`, and a fixed-length prompt (`completion_tokens == 64` in sweep, `128` in standalone), separating `ttft_ms`, `prefill_tok_s`, `decode_wall_tok_s`, and `api_predicted_tok_s`.

| `--pcie-miss-share` | 1K `decode_wall` (tok/s) | 8K `decode_wall` (tok/s) | 32K `decode_wall` (tok/s) | `wall_tg` (1K / 8K / 32K) | `hit%` (1K / 8K / 32K) | `pcie%` (1K / 8K / 32K) |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 0.00 | 218.1 | 212.5 | 228.3 | 189.5 / 177.2 / 187.8 | 67.0 / 75.5 / 77.8 | 0.0 / 0.0 / 0.0 |
| 0.15 | 220.7 | 260.5 | **291.8** | 196.3 / 229.5 / **253.8** | 75.4 / 84.7 / 86.6 | 10.1 / 5.8 / 5.3 |
| **0.25** | **246.7** | **283.3** | 286.0 | **216.6 / 247.7** / 248.7 | 79.4 / 87.0 / 89.0 | 15.4 / 9.5 / 8.1 |
| 0.50 | 214.2 | 219.8 | 249.6 | 188.6 / 197.0 / 219.8 | 88.2 / 92.6 / 93.4 | 23.6 / 13.9 / 12.3 |

- **64K Context Smoke Test (`64,153` prompt tok + `64` decode tok, `--pcie-miss-share 0.25`)**:
  - `--vram-reserve-mib 128`: **Zero OOM**, `3,159.2 tok/s` prefill, **`230.3 tok/s`** decode wall (`203.3` `s1 done`), `7,527 MiB` VRAM.
  - `--vram-reserve-mib 256`: **Zero OOM**, `3,077.1 tok/s` prefill, `224.5 tok/s` decode wall (`199.5` `s1 done`), `7,399 MiB` VRAM.

### Stage 1.5B: AVX-VNNI (`vpdpbusd`) & Adaptive Swap D2H Audit
- **AVX-VNNI**: `objdump -d basalt/bin/basalt | grep -c vpdpbusd` = **`1,303`** instructions (`-mavx2 -mfma -mf16c -mavxvnni -mbmi2` already active in `CMakeLists.txt`).
- **Adaptive Swap D2H**: `tiers.cpp` (`!src.has_resident(s.lout, s.out)`) already skips D2H eviction for experts that have a RAM copy (`18.1 MB` / `1.41 ms` D2H in Stage 1D is only for the few VRAM-only slots).

### Stage 1.5C: Draft Head, Issue `#2433`, & `liburing` `DirectFile`
- **Draft Head**: `dflash2.bind(&native_head, ...)` and `mtp.bind(..., &native_head, ...)` already share `native_head` (`head_i8`, `486 MiB`) on single-GPU (`0 MiB` extra draft head VRAM).
- **Issue `#2433`**: Fixed missing `cudaStreamSynchronize(m.cs)` / `cudaStreamSynchronize(m.copy)` on cancelled `Prefill::Run::execute()` before returning `false`.
- **`liburing` `DirectFile`**: Installed `liburing-dev 2.14-1` and upgraded `src/platform/direct_file.cpp` (`QD=256`, zero `pread` worker threads). Cold benchmark at `--pcie-miss-share 0.25`: **1K `242.6` (`214.7` `s1 done`) | 8K `284.9` (`249.9` `s1 done`) | 32K `260.0` (`229.3` `s1 done`, `3,158.3` prefill tok/s)**.

### Stage 1.5D: GLP Fail-Closed Metadata Checks
- Added fail-closed checks in `control_vectors.cpp` for `glp.mode == "project"`, `glp.hook_point == "residual_stream_post_layer"`, `glp.spec_version` in `1..3`, and `glp.orthonormal == true`.

---

## Stage 1.6: Realistic Sustained PL1 Load Check (4 × 512-Token Coding & Analytical Prompts)

Ran 4 back-to-back `512`-token prompts (`coding_ringbuf`, `math_roofline`, `kernel_pl1_debug`, `cuda_hc_epilogue`) with normal reasoning enabled (`256` reasoning + `256` answer tokens, `temperature=0.6`) on the Stage 1.5 binary (`--pool-workers 12 --adapt-swaps 16 --adapt-decay 0.97 --vram-reserve-mib 128`).

### 1. Summary Comparison
| Configuration | Resident Slots | Total 4-Run Time | Mean `s1 done` (All 4) | Runs 3–4 Sustained Mean | Mean `dL` / `acc%` | CPU Power / Max Temp |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **DFlash 2 + `--pcie-miss-share 0.25` (Winner)** | 4,335 (`4,314 MB`) | **19.17s** | **115.6 tok/s** | **115.5 tok/s** | `2.75` / `56.8%` | **91.7–97.6 W** / **86.0°C** |
| DFlash 2 + `--pcie-miss-share 0.00` | 4,335 (`4,314 MB`) | 19.68s | 112.0 tok/s | 115.0 tok/s | `2.63` / `58.8%` | 99.4–105.5 W / 99.0°C |
| DFlash 2 + `--pcie-miss-share 0.35` | 4,335 (`4,314 MB`) | 19.73s | 115.7 tok/s | 112.5 tok/s | `2.85` / `59.0%` | 90.7–100.6 W / 94.0°C |
| `--drafter mtp` + `--pcie-miss-share 0.25` | 4,475 (`4,451 MB`) | 24.75s | 89.1 tok/s | 87.0 tok/s | `1.85` / `65.8%` | 91.1–97.0 W / 98.0°C |

### 2. Per-Run Breakdown
| Config | Run | `s1 done` (tok/s) | `acc%` | `dL` | `hit%` | `pcie%` | VRAM Max | GPU W / MHz | CPU W / P-Core / E-Core MHz / Temp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| DFlash 2 (`0.25`) | 1 (`coding_ringbuf`) | 107.4 | 58% | 2.7 | 65.3% | 23.6% | 7,611 MiB | 49.7 W / 2,206 | 96.7 W / 4,639 / 3,948 / 75.0°C |
| DFlash 2 (`0.25`) | 2 (`math_roofline`) | 124.1 | 59% | 3.0 | 80.5% | 12.9% | 7,611 MiB | 54.2 W / 2,169 | 97.6 W / 4,902 / 3,989 / 75.0°C |
| DFlash 2 (`0.25`) | 3 (`kernel_pl1_debug`) | 109.9 | 49% | 2.5 | 88.2% | 7.4% | 7,611 MiB | 54.4 W / 2,026 | 91.7 W / 4,835 / 3,973 / 86.0°C |
| DFlash 2 (`0.25`) | 4 (`cuda_hc_epilogue`) | 121.1 | 61% | 2.8 | 86.6% | 9.7% | 7,611 MiB | 54.4 W / 2,037 | 93.2 W / 4,885 / 3,948 / 80.0°C |
| DFlash 2 (`0.00`) | 1 (`coding_ringbuf`) | 102.4 | 61% | 2.7 | 61.8% | 0.0% | 7,615 MiB | 47.4 W / 2,255 | 102.3 W / 4,582 / 4,157 / 91.0°C |
| DFlash 2 (`0.00`) | 2 (`math_roofline`) | 115.7 | 56% | 2.8 | 74.4% | 0.0% | 7,615 MiB | 54.2 W / 2,249 | 105.5 W / 4,841 / 4,158 / 95.0°C |
| DFlash 2 (`0.00`) | 3 (`kernel_pl1_debug`) | 112.6 | 56% | 2.4 | 83.7% | 0.0% | 7,615 MiB | 54.5 W / 1,954 | 99.4 W / 4,817 / 3,917 / 92.0°C |
| DFlash 2 (`0.00`) | 4 (`cuda_hc_epilogue`) | 117.4 | 62% | 2.6 | 78.0% | 0.0% | 7,615 MiB | 54.4 W / 1,991 | 102.4 W / 4,676 / 4,168 / 99.0°C |
| DFlash 2 (`0.35`) | 1 (`coding_ringbuf`) | 88.7 | 52% | 2.0 | 81.5% | 14.6% | 7,611 MiB | 49.3 W / 2,083 | 90.7 W / 4,624 / 4,391 / 84.0°C |
| DFlash 2 (`0.35`) | 2 (`math_roofline`) | 149.2 | 67% | 4.1 | 83.0% | 16.1% | 7,611 MiB | 54.4 W / 2,114 | 100.6 W / 4,884 / 4,071 / 94.0°C |
| DFlash 2 (`0.35`) | 3 (`kernel_pl1_debug`) | 108.9 | 57% | 2.5 | 90.1% | 7.8% | 7,611 MiB | 54.4 W / 2,019 | 94.9 W / 4,814 / 3,947 / 94.0°C |
| DFlash 2 (`0.35`) | 4 (`cuda_hc_epilogue`) | 116.0 | 60% | 2.8 | 88.6% | 10.4% | 7,611 MiB | 54.4 W / 1,971 | 95.4 W / 4,860 / 3,976 / 92.0°C |
| MTP (`0.25`) | 1 (`coding_ringbuf`) | 87.2 | 69% | 2.0 | 51.9% | 24.1% | 7,603 MiB | 51.7 W / 2,400 | 96.5 W / 4,625 / 4,317 / 91.0°C |
| MTP (`0.25`) | 2 (`math_roofline`) | 95.2 | 68% | 2.0 | 82.4% | 9.5% | 7,533 MiB | 54.4 W / 2,156 | 97.0 W / 4,880 / 4,100 / 91.0°C |
| MTP (`0.25`) | 3 (`kernel_pl1_debug`) | 83.1 | 62% | 1.6 | 88.4% | 6.1% | 7,535 MiB | 54.4 W / 2,022 | 91.1 W / 4,837 / 4,102 / 94.0°C |
| MTP (`0.25`) | 4 (`cuda_hc_epilogue`) | 90.9 | 64% | 1.8 | 88.6% | 6.3% | 7,535 MiB | 54.4 W / 1,982 | 91.6 W / 4,836 / 4,078 / 98.0°C |

**Conclusion:** DFlash 2 + `--pcie-miss-share 0.25` (`start_qwen4.sh` already locked to this exact configuration) delivers the fastest total sustained coding/analytical throughput (`115.6 tok/s` mean, `19.17s` total) and lowest CPU thermals (`75–86°C` vs `91–99°C` at `0.00`), beating MTP (`89.1 tok/s`) despite MTP's `+140` extra expert slots.
