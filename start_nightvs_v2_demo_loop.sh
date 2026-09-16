#!/bin/bash
set -u

APP_DIR=/home/nx/nightvs_v2_cpp
INPUT_FILE="$APP_DIR/input_2k45.mp4"
LOG_FILE="$APP_DIR/v2_demo_loop.log"
PID_FILE="$APP_DIR/v2_demo_loop.pid"

# Stop either live-camera mode or an older demo loop. Camera configuration and
# its original launcher are intentionally left unchanged.
if [ -f "$PID_FILE" ]; then
    old_pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$old_pid" ]; then
        kill "$old_pid" 2>/dev/null || true
    fi
fi
pkill -x nightvs_v2 2>/dev/null || true
sleep 1
# The renderer handles SIGTERM gracefully, but may be blocked in a video pull.
# Ensure a stale renderer/wrapper cannot survive and overlay the new loop.
pkill -KILL -x nightvs_v2 2>/dev/null || true
if [ -n "${old_pid:-}" ]; then
    kill -KILL "$old_pid" 2>/dev/null || true
fi

if [ -d /tmp/.X11-unix ]; then
    display_num=$(ls /tmp/.X11-unix/ 2>/dev/null | sort -V | tail -1 | sed 's/X/:/')
    export DISPLAY="${display_num:-:0}"
else
    export DISPLAY=:0
fi

if [ -f /run/user/1000/gdm/Xauthority ]; then
    export XAUTHORITY=/run/user/1000/gdm/Xauthority
fi

export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:${LD_LIBRARY_PATH:-}"

cd "$APP_DIR" || exit 1
: > "$LOG_FILE"
nohup bash -c '
    trap "exit 0" TERM INT
    while true; do
        ./nightvs_v2 /home/nx/nightvs_v2_cpp/input_2k45.mp4
        rc=$?
        echo "[$(date)] playback ended rc=$rc; restarting" >&2
        sleep 0.2
    done
' >> "$LOG_FILE" 2>&1 &

loop_pid=$!
echo "$loop_pid" > "$PID_FILE"
echo "demo loop started: pid=$loop_pid input=$INPUT_FILE log=$LOG_FILE"
