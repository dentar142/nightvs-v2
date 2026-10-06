#!/bin/bash
# Video loops at EOS inside the renderer. Exit the existing instance first.
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export NIGHTVS_INPUT=demo
exec "$APP_DIR/start_nightvs_v2.sh"
