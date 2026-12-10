#!/usr/bin/env bash
# Run on the selected Ubuntu 24.04 VM after recording its rental start time.
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo 'Run with sudo bash bootstrap.sh'; exit 2; }
source /etc/os-release
[[ $ID == ubuntu && $VERSION_ID == 24.04 ]] || { echo 'Use Ubuntu 24.04 R570 CUDA 12.8 image'; exit 2; }
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y --no-install-recommends python3-venv git curl tmux rclone bubblewrap util-linux unzip ca-certificates
mkdir -p /opt/qoherent /content
[[ -x /opt/qoherent/bootstrap/bin/python ]] || python3 -m venv /opt/qoherent/bootstrap
/opt/qoherent/bootstrap/bin/python -m pip install 'uv==0.12.21'
echo 'Host tools ready. Configure Drive and fetch the exact source package next.'
echo 'After fetch, run install_training.sh. Do not activate the training venv in the host shell.'
