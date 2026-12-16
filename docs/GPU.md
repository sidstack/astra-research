# Atlas GPU and cluster runbook

Use the NAB6 control shell in the mounted workspace. These helpers do not issue a grant or start a device session on startup. Test coverage includes generated data, scoring, charts and synthetic pod templates. Treat the live grant, drain, pod startup, credentials, engine and handback as untested until verified during an authorized session.

## Normal inference

Run `source bin/control` in each Bash terminal. Run `bin/lab status` and record the model ID and state. The normal path is a loopback client at http://127.0.0.1:8098 with /running, /v1/models and /v1/chat/completions. The resident Pi identifier configured in the client is qwen4-35b-a3b-iq4r-pi-radiance-mtp-512k. It reads the user's existing local key privately. Do not copy it, echo it or enable shell tracing. Standard benchmark calls use the deployed queue serially. Requesting a different profile can reload an engine. The default client refuses that. If the live state differs, coordinate with the operator.

## Pocket ID

Review the current development section of ~/homelab/docs/worker-access.md and ~/homelab/dev/gpu/README.md. The live instructions take precedence over the helpers. Expected environment is a shared Atlas GPU with 32 GiB device memory. Verify the actual build, GPU, available VRAM, RAM, quotas, volumes, storage and active clients before relying on it.

When cluster work is warranted, request the needed duration in whole hours. For a six-hour research window use an interactive session:

    source bin/control
    bin/cluster request 6 "Astra Lab: inspect Qwen4 runtime and test isolated reversible edits on Atlas, including a temporary GPU drain and verified Pi restoration"

The helper uses ~/homelab/bin/dev-access.py use dev-gpu --agent "Astra Lab" --hours 6 --reason ... . The installed broker supports 1–12 hours. Keep the process alive. Present the current Pocket ID link, matching code, agent, requested action, purpose, start/end and duration to the owner as instructed by the broker. Explain that access includes Secrets, pod exec, model files and the shared GPU. A namespace grant does not reserve the GPU or preempt another user's work. Confirm the approved scope covers the temporary interruption before draining.

On approval the last line gives a private temporary file on NAB6. Use only that exact path within this research shell. Do not use a default kubeconfig. Never save tokens, the credential file or secret contents on Atlas or in the project. Use the same temporary path only in the task's own other shell for simultaneous commands.

    export KUBECONFIG=/run/user/1000/dev-REPLACE/task.kubeconfig
    bin/cluster check
    bin/cluster inventory

There must be three allowed operations (create deployments and pods/exec, get Secrets in dev-gpu) and five denials (cross-namespace requests in immich, flux-system and system-upgrade, creating Roles and patching quotas). The helper checks only authorization, never fetches Secrets. Stop on unexpected results. Use `bin/cluster k` only for dev-gpu. Inspect deployment images, scheduler events, controller readiness and the gpu Lease. If an inspection is denied, report the limitation. No cross-namespace workloads, cluster administration, role changes, GitOps or permanent configuration changes.

## Read-only audit

Use live configuration to establish exact engine identities and flags. Inspect only necessary keys. Record config and artifact hashes and verify model directories, preprocessing, tokenizer and actual parameter formats.

    bin/cluster k get deploy qwen4radpi512 qwen4rad512 -o 'custom-columns=NAME:.metadata.name,IMAGE:.spec.template.spec.containers[0].image'
    mkdir -p work/audit
    pod=lab-$(python3 -B -c 'import secrets;print(secrets.token_hex(6))')
    python3 -B tools/pod.py audit "$pod" 900 > work/audit/"$pod".json
    bin/cluster k create --dry-run=server -f work/audit/"$pod".json -o name

Review that manifest before creating it. The audit pod requests CPU only. It uses the router's CPU image, read-only assets subdirectories /pi and /base, no automatic service-account token, and /tmp ephemeral storage on the worker. Verify current image tools, claims, pod security and capacity. Use only during an approved window.

    bin/cluster k create -f work/audit/"$pod".json
    bin/cluster k wait --for=condition=Ready "pod/$pod" --timeout=120s
    bin/cluster k exec "$pod" -c editor -- sh -ec 'ls -lh /pi /base; sha256sum /pi/*.rad /base/*.rad' > work/audit/"$pod".txt
    bin/cluster k delete pod "$pod" --wait=true

Always remove your audit pod even if a prior command failed. Stream tensors. Do not download full models to NAB6.

## Exclusive experiment

Only when the owner has approved the temporary service interruption, current users have drained, Pi is the single ready profile and you have a restoration path, review bin/exclusive, bin/engine and tools/pod.py. Coordinate the window through the current controller policy. Never delete or force the Lease. The helper uses the documented manual development path and assumes the router's termination hook drains its engine. Stop if these assumptions change. A pod deadline does not restore the router. Keep an operator shell open.

In terminal A after checking authorization and scope, for example:

    bin/exclusive --approved-idle-window 30

The argument is minutes, 5–90 per window. The helper checks credential lifetime with a restoration margin, dry-runs a scratch pod, checks idle clients and metrics twice, scales only llama-router to zero, waits for no active pods or desired engines, creates one bounded scratch pod and forwards 127.0.0.1:28105. The CPU editor and GPU server share an emptyDir at /tmp. The original /pi and /base mounts are read-only. Both containers start idle. Record the unique pod name and deadline. The shell needs stdin. Leave it running, including during port-forward use. Use a shorter window if the remaining task budget requires it.

In terminal B with the same task environment, replace POD with the printed pod name. Check /opt/radiance, tools, live config and available worker space first. Verify the engine digest and read-only model hash against audit results. The launcher extracts only the relevant live YAML from llama-config. It expects exactly one RAD in the relevant mount and a compatible loopback port. Each run writes hashes and startup records to work/POD.

    bin/engine POD pi
    curl -qfsS http://127.0.0.1:28105/v1/models
    bin/lab run discovery isolated-control --endpoint isolated --artifact SHA256 --model MODEL_ID
    bin/engine POD stop

Use actual 64-character lowercase artifact digests and exact served IDs. Verify a small image request, uninstrumented versus no-op parity, token order and complete outputs before trusting any capture. For base use `bin/engine POD base`. For an isolated format-aware export, create /tmp/candidate.rad in the editor container, rehash it and use `bin/engine POD copy` with the matching Pi-compatible config. Do not overwrite any origin. Stop one engine before loading another. Measure memory peaks and real request latency. Report any unsupported architecture or exporter honestly. Do not mistake the pod's readiness for engine readiness. These scripts supply lifecycle operations, not a claim of model format or hook compatibility.

## Handback

Stop the scratch engine. Save only required bounded traces, candidate deltas and hashes under work/ on Atlas. Type `release` into terminal A. The exit handler deletes only the session's scratch pod and scales the router back to one. Recheck `bin/cluster inventory`, `bin/lab status`, the original ready profile and a small live request. Confirm no remaining scratch pod or port forward. A crash, hard kill, expiration or failed cleanup requires manual checks. If interrupted, inspect your unique pod identity and all active consumers, delete only your own scratch pod and wait. Once no conflicting worker occupies the GPU, restore the router if this session drained it:

    bin/cluster k scale deploy/llama-router --replicas=1
    bin/cluster k rollout status deploy/llama-router --timeout=150s
    bin/lab status

Notify the owner promptly if recovery is blocked. Do not acquire admin access. Arrange a fresh scoped approval if necessary. Finish by running `bin/cluster close` once with the broker path and `unset KUBECONFIG` in each task shell. The command removes the local private file, not the server's expiring binding. Follow current broker rules for early revocation. End any heartbeat created for the new session.
