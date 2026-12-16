#!/bin/bash
# Run from repo root with the profile and a fresh output directory.
set -eu
if [ "$#" -lt 2 ]; then echo "Usage: $0 PROFILE OUTPUT_DIR [TASK ...]" >&2; exit 2; fi
if [ -z "${ROCKET_XVFB:-}" ]; then
    exec env ROCKET_XVFB=1 xvfb-run -a -s '-screen 0 1600x1000x24' bash "$0" "$@"
fi
[[ "$XAUTHORITY" == *xvfb-run* ]]
mkdir -p "$2"
profile=$(mktemp -d)
google-chrome --user-data-dir="$profile" --no-first-run --no-default-browser-check --disable-dev-shm-usage --window-size=1600,1000 --window-position=0,0 https://excalidraw.com/ >"$2/chrome.log" 2>&1 &
chrome=$!
trap 'kill "$chrome" 2>/dev/null || true; wait "$chrome" || true; rm -rf -- "$profile"' EXIT
sleep 6
xwininfo -root -tree | grep -i Excalidraw | head -2
snapshot() {
    python3 -c 'from PIL import ImageGrab; import sys; im=ImageGrab.grab(); im.thumbnail((960,540)); im.save(sys.argv[1])' "$2/$1.png"
}
snapshot blank "$2"
export OPENDIVE_TRACE=1
tasks=("${@:3}")
if [ "${#tasks[@]}" -eq 0 ]; then tasks=('draw one circle' 'turn it into a rocket'); fi
for task in "${tasks[@]}"; do
    rc=0
    timeout -s INT 480 target/release/opendive --config "$1" run --delay 0 --task "$task" || rc=$?
    label=${task##* }
    snapshot "${label//[^a-zA-Z0-9_-]/_}" "$2"
    if [ "$rc" != 0 ]; then echo "Incomplete turn ($rc) $task"; failed=$rc; fi
done
exit "${failed:-0}"
