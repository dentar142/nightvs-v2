#!/bin/bash
# Run in the owning graphical session: never guess DISPLAY or Xauthority.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:${LD_LIBRARY_PATH:-}
exec /usr/bin/python3 "$APP_DIR/nightvs_supervisor.py"
