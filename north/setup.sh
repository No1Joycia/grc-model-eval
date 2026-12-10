#!/usr/bin/env bash
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Run with sudo bash north/setup.sh'; exit 2; }
here="$(cd "$(dirname "$0")/.." && pwd)"
uv=/opt/qoherent/bootstrap/bin/uv
venv=/opt/qoherent/north-training-v1
[[ -x "$uv" ]] || { echo 'Existing Hyperstack bootstrap/uv is required'; exit 2; }
[[ -n "${HF_HOME:-}" ]] || { echo 'Set HF_HOME to the explicitly chosen scratch disk'; exit 2; }
mkdir -p "$HF_HOME"
"$uv" venv --python 3.12 --allow-existing "$venv"
"$uv" pip install --python "$venv/bin/python" --torch-backend cu128 -r "$here/north/requirements-linux.lock"
"$uv" pip check --python "$venv/bin/python"
"$venv/bin/python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
