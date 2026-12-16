#!/bin/bash
# Unix time, VRAM bytes, serving cgroup bytes, cgroup anonymous bytes, host available KiB
set -eu
kubectl exec "$1" -- sh -c 'for i in $(seq 1 230); do
 echo "$(date +%s) $(cat /sys/class/drm/card*/device/mem_info_vram_used) $(cat /sys/fs/cgroup/memory.current) $(grep "^anon " /sys/fs/cgroup/memory.stat|cut -d " " -f2) $(awk "/MemAvailable/{print \$2}" /proc/meminfo)"
 sleep 1
done'
