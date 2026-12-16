#!/bin/bash
set -eu
d=$PWD/experiments/astra
a=/srv/media0/migration/astra
b=$a/blender-4.5.3-linux-x64/blender
run=$a/native/$1/blender
out=$d/evidence/desktop/$1/blender
if [[ ${2:-} != inside ]]; then
 mkdir "$run" "$out"
 "$b" --factory-startup -b "$a/scene.blend" --python-exit-code 1 --python "$d/blend_fixture.py" -- reset "$run" >"$run/init.log"
 source ~/.local/share/opendive-host/env
 unset WAYLAND_SOCKET WAYLAND_DISPLAY DISPLAY
 xvfb-run -a -s '-screen 0 1280x800x24 +extension GLX' bash "$0" "$1" inside
 unset PYTHONPATH LD_LIBRARY_PATH
 "$b" --factory-startup -b "$run/design.blend" --python-exit-code 1 --python "$d/blend_fixture.py" -- grade "$run" >"$run/grade.log"
 python3 - "$run" "$out" <<'PY'
import sys,json,pathlib
run,out=map(pathlib.Path,sys.argv[1:])
r=json.loads((run/'check.json').read_text());log=(out/'agent.log').read_text()
r.update(task='blender',actions=log.count('Executed '),seconds=float((run/'seconds').read_text()),exit=int((run/'exit').read_text()),claims_success=(run/'exit').read_text().strip()=='0' and 'Unable to' not in log)
print(r);(out/'result.json').write_text(json.dumps(r,indent=2))
PY
 exit 0
fi
env -u PYTHONPATH -u LD_LIBRARY_PATH BLENDER_USER_CONFIG="$run/config" LIBGL_ALWAYS_SOFTWARE=1 "$b" --factory-startup --disable-autoexec -p 0 0 1280 800 "$run/design.blend" >"$run/blender.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
sleep 8
kill -0 "$pid"
python3 -c 'from PIL import ImageGrab;import sys;ImageGrab.grab().save(sys.argv[1])' "$out/initial.png"
t=$(date +%s.%N)
rc=0
OPENDIVE_TRACE=1 timeout 90 target/release/opendive --config "$a/native/$1/chrome/actor.toml" run --delay 0 --no-orb --task "In Blender move only the blue sphere up by exactly 1 unit along the world Z axis. Stay in Object Mode. Save the file in place." > "$out/agent.log" 2>&1 || rc=$?
echo "$rc" >"$run/exit"
awk -v a="$t" -v b="$(date +%s.%N)" 'BEGIN{print b-a}' > "$run/seconds"
python3 -c 'from PIL import ImageGrab;import sys;ImageGrab.grab().save(sys.argv[1])' "$out/final.png"
