set -eu
cd /tmp
p=$(cat pid)
grep -q radiance /proc/$p/comm
kill -TERM "$p"
for n in $(seq 1 50); do
 if ! kill -0 "$p" 2>/dev/null || grep -q '^State:.*Z' /proc/$p/status; then mv pid "stopped.$p";exit 0;fi
 sleep 1
done
exit 1
