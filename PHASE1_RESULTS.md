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
