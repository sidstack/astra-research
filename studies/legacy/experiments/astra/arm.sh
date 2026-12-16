#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?name}
split=${2:-dev}
date +%s > "evidence/$name-$split.start"
python3 ground.py "$name" "$split"
if test "$split" = dev; then python3 regress.py "$name"; fi
date +%s > "evidence/$name-$split.end"
