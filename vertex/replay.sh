#!/bin/bash
# Usage (in the image): replay.sh <out-dir-on-the-mounted-bucket> [extra replay args]
# Refuses to run without a GPU: on CPU the generator draws different inputs, and that run belongs on a CPU host.
set -euo pipefail
OUT=${1:?out dir}; shift
PY=/app/.venv/bin/python
$PY -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda', ok, torch.__version__, torch.cuda.get_device_name(0) if ok else '-'); sys.exit(0 if ok else 3)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
$PY -m tolerance_map replay --sweep /opt/audit/qr/sweep.csv --target geqrf_bf16in --out /tmp/replay "$@"
echo "===== replay.md"; cat /tmp/replay/replay.md
mkdir -p "$OUT" && cp /tmp/replay/replay.md /tmp/replay/replay.csv "$OUT"/ && echo "written to $OUT"
