#!/usr/bin/env bash
# Raspberry Pi: install Edge YOLO via ONNX Runtime (small; no CUDA/torch).
set -euo pipefail
cd "$(dirname "$0")"

echo "Disk before:"
df -h / | tail -1

python3 -m pip cache purge 2>/dev/null || true
rm -rf "${HOME}/.cache/pip" "${HOME}/.cache/ultralytics" 2>/dev/null || true

if [[ ! -d venv ]]; then
  python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install -U pip setuptools wheel
python -m pip install --no-cache-dir -r requirements.txt
python -m pip install --no-cache-dir -r requirements-yolo.txt

if [[ ! -f models/yolo11n.onnx ]]; then
  echo "ERROR: models/yolo11n.onnx missing. git pull the repo (model is committed)."
  exit 1
fi

echo "Disk after:"
df -h / | tail -1
python - <<'PY'
import onnxruntime as ort
print("onnxruntime", ort.__version__)
from inference.edge_yolo import EdgeYOLO
y = EdgeYOLO()
assert y.load(), y.error
print("model OK:", y.model_name)
PY
echo "Done. Run: source venv/bin/activate && python app.py --port /dev/ttyAMA0"
