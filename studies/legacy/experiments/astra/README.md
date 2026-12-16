# Astra 01 · Qwen4/Pi

Read [the findings](REPORT.md), [inventory](INVENTORY.md), [predeclared rules](protocol.md), [paired results](evidence/results.json) and [decision](evidence/decision.json). All inference is local. The only persistent weight edits are reproducible recipes with per-plane checksums. They require the exact original RADs. No checkpoint redistribution, server hooks, task-specific policy, or production route changes.

## Paths and integrity

Run commands at the OpenDive repository root on NAB6. First verify the archived evidence with `(cd experiments/astra && sha256sum --quiet -c SHA256SUMS)`. Run `python3 experiments/astra/audit_results.py` to recompute the primary comparisons and verify the archived receipts offline. Original sources and the lockfile are pinned in evidence/source.sha256. For offline checks on the original host use `python3 experiments/astra/tests.py` and `python3 experiments/astra/test_transfer.py`. The first needs the external split files. The second runs with Python and Pillow alone. Preserve this evidence. Use a separate project copy for a rerun, move the old evidence directory aside in that copy, and start with a new evidence directory. Copy the .sha256 files from the archive to that directory as reference checks. The path of the checkout affects build digests. A binary mismatch is a different build and must be recorded separately. Use a fresh /srv/media0/migration/astra workspace or a new external directory at that mount in an isolated environment. Every script uses that scratch location. Existing trials and immutable inputs must never be overwritten. Native workspaces are created exclusively. No dependencies are installed into the project or system environment.

The evidence directory holds JSONL model outputs (no private OSWorld prompts), engine timing records, memory samples, score summaries, freeze manifests, original and export hashes and non-private fixture screenshots. Full model files never leave Atlas. Large public data and private temporary environment files stay on the host. Match the release build recorded in evidence/actor.sha256. evidence/freeze.sha256 includes the initial binary before the retry fix, and native-freeze.sha256 the intermediate schema. Use actor.sha256 for the final harness. harness.patch applies to the dirty starting source of this session, **not** a pristine upstream checkout. Do not reapply in this workspace.

Use Python 3.14 with Pillow 12.1.1, Tk and the existing Xvfb host environment for desktop tests. Build with the original lockfile. Capture the source inputs next to each run.

```sh
d=experiments/astra
a=/srv/media0/migration/astra
source ~/.local/share/opendive-host/env
cargo test --release --locked
cargo build --release --locked --bin opendive
sha256sum -c "$d/evidence/actor.sha256"
sha256sum -c "$d/evidence/strelka.sha256"
```

The existing pilot inputs are required for history.py. The Pro revision is pinned by scripts/screenspot.py. Download screenspot_web_v2.json as web.json and screenspotv2_image.zip as web.zip to the external directory from [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/tree/5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c). The other public archive is the [Radiance v2.6.0 source](https://codeberg.org/api/v1/repos/StillDeadcode/radiance/archive/v2.6.0.zip). Match evidence/external.sha256 for downloads. Download Blender's [Linux x64 4.5.3 release](https://download.blender.org/release/Blender4.5/) and verify the listed SHA-256 before extracting in the external directory. The script uses its factory configuration and disabled auto-execution. A separate Python 3.11 environment creates Blender scenes on CPU. CPU-rendered file hashes can vary across hosts. Keep the generated set fixed across arms. The exact scene and rendered inputs for this study are in evidence/renders. If using them instead of rendering, copy scene.blend and scene0.png through scene3.png into the scratch directory and preserve evidence/scenes.json in the rerun directory.

```sh
unset PYTHONPATH WAYLAND_DISPLAY WAYLAND_SOCKET
uv=$HOME/.local/share/atlas-ops/uv
export UV_CACHE_DIR=$a/cache UV_PYTHON_INSTALL_DIR=$a/python
"$uv" venv --python 3.11 "$a/blender"
"$uv" pip install --python "$a/blender/bin/python" -r "$d/requirements-blender.txt"
python3 "$d/history.py"
"$a/blender/bin/python" "$d/split.py"
"$a/blender/bin/python" "$d/scenes.py"
python3 "$d/tests.py"
```

Keep the private dev.json, val.json and final.json under the external directory. Only hashes of final inputs are in the repository. The split script attempts downloads from a pinned source. A transient failed download can change its selection. Treat any nonmatching manifest as a different experiment. Never inspect or score final prompts during selection. Use a new untouched final set after disclosure.

## Load and compare on a reserved GPU

Only for the owner-authorized development window. Read ~/homelab/docs/worker-access.md and ~/homelab/dev/gpu/README.md. Request a fresh one-hour grant via ~/homelab/bin/dev-access.py use dev-gpu. Use the returned process-local KUBECONFIG and check the three expected allowed and five denied operations as documented. Check deployments, claims, services, router logs, connection counts and the ready Pi route. Never expose credentials or take over a busy route. Budget enough time to hand back before expiration. Run router.py before reserving. Use a unique pod name prefixed astra- throughout.

```sh
python3 "$d/router.py"
audit=astra-audit-$(date +%s)
python3 "$d/pod.py" audit "$audit" | kubectl create -f -
kubectl wait --for=condition=Ready "pod/$audit" --timeout=90s
kubectl exec -i "$audit" -- python3 - < "$d/audit.py" > "$d/evidence/tensors.json"
kubectl exec -i "$audit" -- python3 - < "$d/vocab.py" > "$d/evidence/tokenizer.json"
kubectl delete pod "$audit" --wait=true
python3 "$d/ground.py" router diag
python3 "$d/ground.py" router dev
```

Stop on any digest or directory mismatch. Keep the following process running in an interactive shell. It drains the router, waits for no GPU consumers and creates one isolated pod with two containers. Both mount the originals read-only. Only one serves and accesses the GPU. A second container uses Python to stream the export into a shared emptyDir. The editor has a 2 GiB limit. The 65 GiB server limit is unchanged. A 38-minute read deadline initiates handback. Do not depend on the pod deadline to restore the router.

```sh
pod=astra-rad-$(date +%s)
echo "$pod"
"$d/reserve.sh" "$pod"
```

Use the same approved context, pod name, d and a in a second shell. Wait for reserved. For the current frozen binary the comparable native control is ctrlFixed. Older ctrl and baseline GUI traces are separate harness diagnostics. Use an empty output location. Save the server log before changing arms. The server's startup line and a successful inference request verify the export. Port forwarding must be bound only to loopback. A failed connection while the server starts can end kubectl port-forward. Restore the port forward only after in-pod health succeeds, never restart an occupied router.

```sh
bash "$d/sample.sh" "$pod" > "$d/evidence/memory.tsv" &
"$d/engine.sh" "$pod" ctrl
"$d/arm.sh" ctrl
python3 "$d/views.py" ctrl
bash "$d/native.sh" ctrlFixed
bash "$d/web.sh" ctrlFixed
bash "$d/blend.sh" ctrlFixed
kubectl exec "$pod" -c editor -- cat /tmp/server.log > "$a/ctrl-server.log"
for arm in plus minus early; do
  bash "$d/compare.sh" "$pod" "$arm" || break
  kubectl exec "$pod" -c editor -- cat /tmp/server.log > "$a/$arm-server.log"
done
python3 "$d/report.py"
bash "$d/repeat.sh" "$pod"
```

Use engine.sh with exactly one of plus, minus or early to inspect one saved recipe. The proof of identity is the full SHA in evidence/export-ARM.json. Never overwrite a model in /models or /base. A ref load writes back the original planes and restarts only the private service. The restore mode verifies the scratch digest and leaves it stopped. The ground.py code refuses final evaluation until the recorded decision advances.

## Disable and rollback

On the task shell, run `experiments/astra/engine.sh "$pod" restore` if the scratch export is still modified. To discard everything even after a failed export, type `release` and Enter in the reservation terminal. Its trap deletes only this experiment pod and sets the router to one replica. No production model files or profiles are patched. If the controlling process was killed, verify that only your pod occupies the namespace, delete that named pod, then scale only deployment/llama-router to one. Never delete the GPU lease. Wait for Pi preload and check the authenticated /running and /v1/models, engine readiness, image and current profile using runtime.sh. Remove the temporary credential file and its empty directory. Authorization expires separately at the broker.

```sh
kubectl get deployment,pods
bash experiments/astra/runtime.sh
sha256sum -c experiments/astra/evidence/strelka.sha256
```

To undo the separate source change, run `git apply --reverse --check experiments/astra/harness.patch` before `git apply --reverse experiments/astra/harness.patch` and rebuild. This does not revert unrelated local edits. No desktop instance was forcibly restarted.

## Additional replication and drawing diagnostic

After a tied attention screen with no eligible candidate, the pinned run used `bash experiments/astra/repeat_native.sh "$pod"` to recheck GUI variability on the control and early attention edit. This also restored the original scratch checksum. Run only for that decision and only with sufficient grant time. Save the filtered timings and results using report.py before the reservation ends. See the section on rollback above to release the reservation and verify the preloaded model. The memory sampler can stop when the pod is deleted.

The separate optional pixel contract is in pixel-stroke.patch. Apply only to an isolated checkout with the frozen harness already present. The generated coordinates are logged after conversion in OpenDive. The emitted stroke vertices are evaluated from actual pointer events in pen.py. No fitting helper is available to the actor. The grader simplifies recorded motion with a 5-pixel Douglas–Peucker tolerance, requires a single closed outline and checks count, orientation, angles, edge lengths, extent, and proportions. geometry.py is an independent one-response diagnostic on a blank white board that rasterizes the original predicted vertices. The two tests use different layouts and share the six primitive families. They are development evidence and do not use the sealed web examples.

```sh
mkdir "$a/spatial"
cp -R Cargo.toml Cargo.lock src prompts "$a/spatial/"
(cd "$a/spatial" && git apply "$OLDPWD/experiments/astra/pixel-stroke.patch" && cargo test --release --locked && cargo build --release --locked --bin opendive)
# On the idle original Pi after handback. Sampling requires the temporary context.
bash "$d/sample-live.sh" deploy/qwen4radpi512 > "$d/evidence/routed-memory.tsv" &
sampler=$!
bash "$d/routed.sh"
wait "$sampler"
python3 "$d/finish.py"
```

The diagnostic uses the same isolated executable for both arms. It sets the opt-in agent setting stroke_pixels only for the pixel arm. Disable by omitting it or setting it false. The primary frozen executable has no pixel patch. The load test sends 20 trios of synchronized streaming requests over separate local connections, using one short listener text and two different development images per trio. It is a synthetic interference test, not speech replay or a voice-latency measurement.


## Browser drawing replication

[Rules](transfer.md) and [frozen inputs](evidence/transfer.sha256) describe the follow-up study. Use the same isolated binary and local Pi route after the native run. It uses a fresh temporary Chrome profile per trial. All browser navigation stays local. Output is written once. Image grading can be repeated on a copy without the router using the final command. It also loads checks.json from the preceding stages.

```sh
source ~/.local/share/opendive-host/env
sha256sum -c "$d/evidence/transfer.sha256"
sha256sum -c "$d/evidence/geometry.sha256"
python3 "$d/test_transfer.py"
python3 "$d/router.py"
python3 "$d/transfer.py"
python3 "$d/transfer_report.py"
```

The optional patch has no effect on a stock installed binary. In the isolated checkout only, enable with `stroke_pixels = true` inside the existing `[agent]` section. Remove the setting or set it to false to disable. To remove the code, run `git apply --reverse --check /absolute/path/to/pixel-stroke.patch` and then `git apply --reverse /absolute/path/to/pixel-stroke.patch` from that isolated checkout before rebuilding. The profile model ID and weights stay the same.

## Final diagnostics

See [reasoning.md](reasoning.md) for the additional checks of preservation and tool choice. Unlike a main comparison these use only the unedited router. Run the first two commands on the existing host without a GPU to regrade stored data on a copy. In a fresh rerun with all preceding stages complete, use the last block to issue the actual requests once.

```sh
python3 experiments/astra/audit_results.py
python3 experiments/astra/reasoning.py
```

```sh
source ~/.local/share/opendive-host/env
sha256sum -c experiments/astra/evidence/reasoning.sha256
python3 experiments/astra/reasoning.py run
cargo test --release --locked --bin opendive agent::tests::listening_intents -- --exact --ignored --nocapture > experiments/astra/evidence/intents.log 2>&1
python3 experiments/astra/router.py > experiments/astra/evidence/ready.json
python3 experiments/astra/receipt.py
```
