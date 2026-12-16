#!/bin/bash
# Start after the four arms have finished, with early resident. Reverse the order.
set -euo pipefail
d=experiments/astra
pod=${1:?pod}
python3 "$d/select_arm.py"
decision(){ python3 -c 'import json,sys;print(json.load(open("experiments/astra/evidence/decision.json"))[sys.argv[1]])' "$1"; }
best=$(decision best)
reload_model(){
  "$d/engine.sh" "$pod" "$1"
  curl --retry 6 --retry-connrefused --retry-delay 1 -sf --max-time 2 http://127.0.0.1:28105/health
}
if [[ $best != early ]]; then reload_model "$best"; fi
"$d/arm.sh" repeatPicked
if [[ $(decision validate) == True ]]; then "$d/arm.sh" picked1 val; fi
reload_model ref
"$d/arm.sh" repeatControl
if [[ $(decision validate) == True ]]; then
  "$d/arm.sh" control1 val
  "$d/arm.sh" control2 val
  reload_model "$best"
  "$d/arm.sh" picked2 val
  python3 "$d/select_arm.py"
fi
