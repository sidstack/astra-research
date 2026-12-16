#!/bin/bash
set -e
source ~/.local/share/opendive-host/env
unset WAYLAND_DISPLAY WAYLAND_SOCKET DISPLAY
for task in retry editor draw; do
 ASTRA_XVFB=1 xvfb-run -a -s '-screen 0 1280x800x24' python3 experiments/astra/desktop.py "$1" "$task"
done
