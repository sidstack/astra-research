#!/bin/bash
# Owner-authorized load study on original Pi. No changes to router settings.
set -euo pipefail
d=experiments/astra
python3 "$d/router.py" >/dev/null
sha256sum -c "$d/evidence/geometry.sha256" >/dev/null
python3 "$d/geometry.py" router
source ~/.local/share/opendive-host/env
python3 "$d/pen.py"
python3 "$d/load.py" router
python3 "$d/extra.py"
