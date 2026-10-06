#!/usr/bin/env python3
"""Session-owned kiosk: wait for a monitor, recover with bounded retries."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import time

APP = Path(__file__).resolve().parent
running = True
child = None

def stop(_signum=None, _frame=None):
    global running
    running = False

def stop_child():
    global child
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    child = None

def monitor_present():
    try:
        result = subprocess.run(['xrandr', '--query'], capture_output=True,
                                text=True, timeout=5)
        return result.returncode == 0 and any(
            ' connected' in line for line in result.stdout.splitlines())
    except (OSError, subprocess.TimeoutExpired):
        return False

def camera_present():
    try:
        result = subprocess.run([str(APP / 'nightvs_v2'), '--find-camera'],
                                capture_output=True, text=True, timeout=5)
        return result.returncode == 0 and result.stdout.strip().startswith('/dev/video')
    except (OSError, subprocess.TimeoutExpired):
        return False

def main():
    global child
    if not os.environ.get('DISPLAY'):
        raise SystemExit('NightVS must start inside its X11 graphical session')
    runtime = Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp'))
    lock = open(runtime / ('nightvs-v2-%d.lock' % os.getuid()), 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('NightVS already running: use D/A or exit existing instance first')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    mode = os.environ.get('NIGHTVS_INPUT', 'camera')
    if mode not in ('camera', 'demo'):
        raise SystemExit('NIGHTVS_INPUT must be camera or demo')
    log = open(APP / 'v2cpp.log', 'a', buffering=1)
    state = None
    retry_at = 0
    failures = 0
    try:
        while running:
            ready = monitor_present()
            if not ready:
                next_state = 'waiting for connected monitor / X11'
                stop_child()
            elif child is None and mode == 'camera' and not camera_present():
                next_state = 'waiting for compatible MJPG camera'
            elif child is None and mode == 'demo' and not (APP / 'input_2k45.mp4').is_file():
                next_state = 'waiting for demo file'
            else:
                next_state = 'running'
                if child is not None and child.poll() is not None:
                    code = child.returncode
                    child = None
                    if code == 0:
                        break  # Preserve Escape's intentional exit until next session/boot.
                    failures += 1
                    retry_at = time.monotonic() + min(60, 5 * 2 ** min(failures, 4))
                    log.write('renderer exited %d; retry delayed\n' % code)
                if child is None and time.monotonic() < retry_at:
                    next_state = 'retry waiting'
                if child is None and time.monotonic() >= retry_at:
                    for args in (['xrandr', '--auto'], ['xset', 's', 'off'],
                                 ['xset', 's', 'noblank'], ['xset', '-dpms']):
                        try:
                            subprocess.run(args, stdout=subprocess.DEVNULL,
                                           stderr=subprocess.DEVNULL, timeout=5)
                        except (OSError, subprocess.TimeoutExpired):
                            pass
                    cmd = [str(APP / 'nightvs_v2')]
                    if mode == 'demo':
                        cmd.append(str(APP / 'input_2k45.mp4'))
                    try:
                        child = subprocess.Popen(cmd, cwd=APP, stdout=log, stderr=log)
                        log.write('renderer pid=%d input=%s\n' % (child.pid, mode))
                    except OSError as error:
                        log.write('renderer launch failed: %s\n' % error)
                        retry_at = time.monotonic() + 60
                        next_state = 'retry waiting'
            if next_state != state:
                log.write(time.strftime('[%Y-%m-%d %H:%M:%S] ') + next_state + '\n')
                state = next_state
            time.sleep(2)
    finally:
        stop_child()
        log.close()

if __name__ == '__main__':
    main()
