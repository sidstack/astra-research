#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
pod=${1:?reserved pod name}
arm=${2:?arm}
[[ $pod == astra-* && $arm =~ ^(ctrl|plus|minus|early|restore|ref|stop)$ ]]
a=/srv/media0/migration/astra
serve(){ kubectl exec "$pod" -c serve -- "$@"; }
serve sh -ec 'if test -s /tmp/test.pid; then
 p=$(cat /tmp/test.pid)
 if kill -0 "$p" 2>/dev/null; then
  grep -q radiance /proc/$p/comm; kill -TERM "$p"
  alive(){ kill -0 "$p" 2>/dev/null && ! grep -q "^State:.*Z" "/proc/$p/status"; }
  for n in $(seq 1 40); do alive || break; sleep 1; done
  ! alive || exit 1
 fi
 rm /tmp/test.pid
fi'
if [[ $arm == stop ]]; then exit 0; fi
log="$a/$arm-$(date +%s)"
mode=$arm
if [[ $mode == ref ]]; then mode=restore; fi
kubectl exec -i "$pod" -c editor -- python3 - "$mode" < export.py > "$log.json"
python3 - "$log.json" "$arm" <<'PY'
import json,sys,shutil,pathlib
d=json.load(open(sys.argv[1]));f=pathlib.Path('evidence')/('export-'+sys.argv[2]+'.json')
if f.exists():assert json.load(f.open())['sha256']==d['sha256']
else:shutil.copy(sys.argv[1],f)
print(d['arm'],d['sha256'],d['seconds'])
PY
if [[ $arm == restore ]]; then exit 0; fi
serve sh -c '/opt/radiance/bin/rad-info --planes "v.pos.weight" /tmp/astra.rad; sha256sum /opt/radiance/bin/radiance'
# Start detached in container. No tty or streams kept open.
serve sh -ec 'setsid /opt/radiance/bin/radiance --config /tmp/test.yaml >/tmp/server.log 2>&1 </dev/null & echo $! >/tmp/test.pid'
for n in {1..100}; do
  if serve curl -sf --max-time 2 http://127.0.0.1:18105/health >/dev/null 2>&1; then
    echo "$arm ready"; serve sh -c 'cat /tmp/server.log' > "$log.log"
    exit 0
  fi
  sleep 2
done
serve sh -c "tail -20 /tmp/server.log"
exit 1
