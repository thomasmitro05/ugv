#!/usr/bin/env bash
# One-time setup of the Local-tier server on the Mac: Python env + DA-V2 Base model.
set -euo pipefail
cd "$(dirname "$0")/.."

BASE_URL="https://huggingface.co/onnx-community/depth-anything-v2-base/resolve/main/onnx/model.onnx"
BASE_RAW="models/depth_anything_v2_base.onnx"
IMGSZ=392
BASE_FIXED="models/depth_anything_v2_base_${IMGSZ}.onnx"

# onnxruntime wheels lag new Python releases; use the newest version that has one
PY=""
for v in 3.14 3.13 3.12 3.11; do
  if command -v "python$v" >/dev/null 2>&1; then PY="python$v"; break; fi
done
[[ -n "$PY" ]] || { echo "Need Python 3.11-3.14 (brew install python@3.14)"; exit 1; }

if [[ ! -x local_server/venv/bin/python ]]; then
  echo "Creating local_server/venv with $PY…"
  "$PY" -m venv local_server/venv
fi
local_server/venv/bin/pip install -q -U pip
local_server/venv/bin/pip install -q -r local_server/requirements.txt

mkdir -p models
if [[ ! -f "$BASE_RAW" ]]; then
  echo "Downloading Depth Anything V2 Base ONNX (~390 MB)…"
  curl -L --fail -o "$BASE_RAW.part" "$BASE_URL"
  mv "$BASE_RAW.part" "$BASE_RAW"
fi
if [[ ! -f "$BASE_FIXED" ]]; then
  # CoreML can only accelerate the model when the input size is fixed
  echo "Fixing model input to ${IMGSZ}x${IMGSZ} for CoreML…"
  local_server/venv/bin/python -m onnxruntime.tools.make_dynamic_shape_fixed \
    --input_name pixel_values --input_shape "1,3,${IMGSZ},${IMGSZ}" "$BASE_RAW" "$BASE_FIXED"
fi

echo "Done. Start the server with: ./local_server/run.sh"
