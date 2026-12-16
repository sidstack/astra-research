#!/bin/bash
set -euo pipefail
d=experiments/astra
pod=${1:?pod}
shift
for name in "$@"; do
  echo "$name" "$(date -u)" 
  sha256sum -c "$d/evidence/actor.sha256" >/dev/null
  "$d/engine.sh" "$pod" "$name"
  curl --retry 6 --retry-connrefused --retry-delay 1 -sf --max-time 2 http://127.0.0.1:28105/health
  "$d/arm.sh" "$name"
  python3 "$d/views.py" "$name"
  bash "$d/native.sh" "$name"
  bash "$d/web.sh" "$name"
  bash "$d/blend.sh" "$name"
done
