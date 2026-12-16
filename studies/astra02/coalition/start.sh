set -eu
cd /tmp
name=$1
mode=$2
if [ -f pid ]; then
 pid=$(cat pid)
 if kill -0 "$pid" 2>/dev/null; then
  grep -q radiance /proc/$pid/comm
  kill -TERM "$pid"
  for i in $(seq 1 40); do
   if ! kill -0 "$pid" 2>/dev/null || grep -q '^State:.*Z' /proc/$pid/status; then break; fi
   sleep 1
  done
 fi
fi
case "$name" in
 base) sed 's@model: /models/.*@model: /base/qwen4-35b-a3b-iq4r-v4.rad@' isolated.yaml >test.yaml;;
 pi) cp isolated.yaml test.yaml;;
 edit) sed 's@model: /models/.*@model: /tmp/astra.rad@' isolated.yaml >test.yaml;;
esac
if [ "$mode" = plain ]; then sed -i "s/num-speculative-tokens: 2/num-speculative-tokens: 0/" test.yaml; mode=stock; fi
mkdir -p astra02 "$3"
sed -i "s/num-speculative-tokens: 2/num-speculative-tokens: 0/" test.yaml
if [ "$mode" = digits ]; then export RADIANCE_HOME=/tmp/coalition/plugin:/opt/radiance/share/radiance; fi
if [ "$mode" = routes ]; then export RADIANCE_HOME=/tmp/v2:/opt/radiance/share/radiance; fi
if [ "$mode" = tap ]; then export RADIANCE_HOME=/tmp/home:/opt/radiance/share/radiance; fi
if [ "$mode" = stock ] || [ "$mode" = tap ]; then export RADIANCE_DUMP_BUF=logits RADIANCE_DUMP_BYTES=993280 RADIANCE_DUMP_DIR=/tmp/$3; fi
setsid /opt/radiance/bin/radiance --config /tmp/test.yaml >"$3"/runtime.log 2>&1 </dev/null &
echo $! >pid
