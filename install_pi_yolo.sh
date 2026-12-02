#!/usr/bin/env bash
# Raspberry Pi: install Edge YOLO deps without NVIDIA CUDA wheels.
set -euo pipefail
cd "$(dirname "$0")"

echo "Disk before:"
df -h / | tail -1

python3 -m pip cache purge || true
rm -rf "${HOME}/.cache/pip" "${HOME}/.cache/ultralytics" || true

if [[ ! -d venv ]]; then
  python3 -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt

echo "Installing CPU torch/torchvision from piwheels (not CUDA)…"
python -m pip install torch torchvision --extra-index-url https://www.piwheels.org/simple

echo "Installing ultralytics (torch already present)…"
python -m pip install -r requirements-yolo.txt

echo "Disk after:"
df -h / | tail -1
python -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('ultralytics OK')"
echo "Done. Run: source venv/bin/activate && python app.py --port /dev/ttyAMA0"
