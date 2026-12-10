#!/usr/bin/env bash
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Run with sudo bash install_training.sh'; exit 2; }
root=/content/nanbeige-campaign/3985d09b70cf
[[ -f $root/training/requirements.txt ]] || { echo 'Run runner.py fetch first'; exit 2; }
/opt/qoherent/bootstrap/bin/uv venv --python 3.11 --allow-existing /opt/qoherent/training
/opt/qoherent/bootstrap/bin/uv pip install --python /opt/qoherent/training/bin/python -r "$root/training/requirements.txt"
/opt/qoherent/training/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
echo 'Training environment ready. Run doctor, then harness.'
