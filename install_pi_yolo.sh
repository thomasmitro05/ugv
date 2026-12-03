#!/usr/bin/env bash
# Raspberry Pi: Edge perception via ONNX Runtime (depth for Auto nav; YOLO kept for later).
set -euo pipefail
cd "$(dirname "$0")"

DEPTH_URL="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
DEPTH_PATH="models/depth_anything_v2_small.onnx"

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

mkdir -p models
if [[ ! -f models/yolo11n.onnx ]]; then
  echo "ERROR: models/yolo11n.onnx missing. git pull the repo."
  exit 1
fi

if [[ ! -f "$DEPTH_PATH" ]]; then
  echo "Downloading Depth Anything V2 Small ONNX (~95 MB)…"
  # need ~200 MB free during download
  curl -L --fail -o "$DEPTH_PATH" "$DEPTH_URL"
fi

echo "Disk after:"
df -h / | tail -1
python - <<'PY'
import onnxruntime as ort
print("onnxruntime", ort.__version__)
from inference.edge_yolo import EdgeYOLO
from inference.edge_depth import EdgeDepth
y = EdgeYOLO()
d = EdgeDepth()
assert y.load(), y.error
assert d.load(), d.error
print("yolo OK:", y.model_name)
print("depth OK:", d.model_name)
PY
echo "Done. Run: source venv/bin/activate && python app.py --port /dev/ttyAMA0"
