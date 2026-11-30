#!/usr/bin/env bash
# Start the posture monitor on the Raspberry Pi's own screen.
# Works from the Pi's desktop terminal and over SSH. Extra options are passed on:
#     ./run.sh --fullscreen
#     ./run.sh --headless --duration 20
set -e
cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-0}"
export PYTHONUNBUFFERED=1  # write log lines immediately, e.g. ./run.sh > run.log &
exec .venv/bin/python -m scripts.run_camera "$@"
