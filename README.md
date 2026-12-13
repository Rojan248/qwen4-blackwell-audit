# qwen4-blackwell-audit

Phase 0 profiling, baseline benchmarks, and architecture audit for serving **Qwen4-35B-A3B** (`STQ-2.500bpw-8GB`) with **Weightless** GLP projective steering on an **RTX 5060 Laptop GPU (8 GB, Blackwell `sm_120`)** over **PCIe 5.0 x8**.

- [`ENGINE_SPEC.md`](ENGINE_SPEC.md) — Baseline 1K/8K/32K benchmarks, `.basalt` binary schema, VRAM breakdown, Nsight Systems trace summary, and top 3 speedup opportunities.
- [`bench_baseline.py`](bench_baseline.py) — Repeatable 1K/8K/32K prefill + decode benchmark with `nvidia-smi` PCIe/clock polling.
- [`start_qwen4.sh`](start_qwen4.sh) — Launcher for `basalt serve` with `--kv nvfp4 --max-context 65536 --ple-io direct --vision dynamic` and GLP projective steering.
