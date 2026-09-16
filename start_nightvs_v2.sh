#!/bin/bash
# Launch exactly one nightvs_v2 instance in camera/kiosk mode.

APP_DIR=/home/nx/nightvs_v2_cpp
LOG="$APP_DIR/v2cpp.log"
DEMO_PID_FILE="$APP_DIR/v2_demo_loop.pid"

# Stop the optional demo-loop wrapper first, otherwise it can respawn its own
# renderer after this launcher starts the camera instance.
if [ -f "$DEMO_PID_FILE" ]; then
    demo_pid=$(cat "$DEMO_PID_FILE" 2>/dev/null || true)
    if [ -n "$demo_pid" ]; then
        kill "$demo_pid" 2>/dev/null || true
        sleep 0.3
        kill -KILL "$demo_pid" 2>/dev/null || true
    fi
    rm -f "$DEMO_PID_FILE"
fi
pkill -f start_nightvs_v2_demo_loop.sh 2>/dev/null || true

pkill -f display_v9_hybrid       2>/dev/null
pkill -f quad_v2.py              2>/dev/null
pkill -f quad_nightvs_live       2>/dev/null
pkill -x nightvs_v2              2>/dev/null
sleep 1

if [ -d /tmp/.X11-unix ]; then
    DN=$(ls /tmp/.X11-unix/ 2>/dev/null | sort -V | tail -1 | sed 's/X/:/')
    export DISPLAY="${DN:-:0}"
else
    export DISPLAY=:0
fi
if [ -f /run/user/1000/gdm/Xauthority ]; then
    export XAUTHORITY=/run/user/1000/gdm/Xauthority
else
    XA=$(find /run/user/ -name Xauthority 2>/dev/null | head -1)
    [ -n "$XA" ] && export XAUTHORITY="$XA"
fi
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/aarch64-linux-gnu/tegra:${LD_LIBRARY_PATH:-}

# Disable screen blanking/DPMS for unattended full-screen display. These are
# best-effort because some desktop sessions do not expose every X extension.
xset s off 2>/dev/null || true
xset s noblank 2>/dev/null || true
xset -dpms 2>/dev/null || true

echo "[$(date)] start DISPLAY=$DISPLAY XAUTHORITY=$XAUTHORITY" >> "$LOG"

cd "$APP_DIR"
nohup ./nightvs_v2 >> "$LOG" 2>&1 &
PID=$!
echo "PID=$PID" >> "$LOG"
echo "started, pid=$PID  log=$LOG"
