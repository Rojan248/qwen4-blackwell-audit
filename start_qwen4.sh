#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f /etc/profile.d/cuda.sh ]; then
  set +u
  # shellcheck disable=SC1091
  source /etc/profile.d/cuda.sh
  set -u
fi
export PATH="${HOME}/.local/bin:${PATH}"

cd "${SCRIPT_DIR}/basalt"
exec ./bin/basalt serve models/Qwen4-35B-A3B-STQ-2.500bpw-8GB.basalt \
  --kv nvfp4 \
  --max-context 65536 \
  --ple-io direct \
  --vision dynamic \
  --control-vector models/qwen4-cyber/qwen4-perlayer-glp.gguf \
  --cvec-mode project \
  --cvec-dir per-layer \
  --pool-workers 12 \
  --adapt-swaps 16 \
  --adapt-decay 0.97 \
  --pcie-miss-share 0.25 \
  --vram-reserve-mib 128 \
  "$@"
