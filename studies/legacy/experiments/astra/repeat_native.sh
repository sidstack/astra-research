#!/bin/bash
# Narrow replication of the original desktop control and the tied attention edit.
set -euo pipefail
d=experiments/astra
a=/srv/media0/migration/astra
pod=${1:?pod}
test -s "$d/evidence/repeatControl-dev.end"
sha256sum -c "$d/evidence/actor.sha256" >/dev/null
python3 -c 'import json;d=json.load(open("experiments/astra/evidence/decision.json"));assert d["best"]=="early" and not d["validate"]'
for label in againControl againEarly; do
 if test "$label" = againEarly; then
   "$d/engine.sh" "$pod" early
   curl --retry 6 --retry-connrefused --retry-delay 1 -sf --max-time 2 http://127.0.0.1:28105/health
 fi
 kubectl exec "$pod" -c editor -- cat /tmp/server.log > "$a/$label-before.log"
 bash "$d/native.sh" "$label"
 bash "$d/web.sh" "$label"
 bash "$d/blend.sh" "$label"
 kubectl exec "$pod" -c editor -- cat /tmp/server.log > "$a/$label-after.log"
done
"$d/engine.sh" "$pod" restore
