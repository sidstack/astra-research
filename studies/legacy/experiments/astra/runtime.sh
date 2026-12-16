#!/bin/bash
# Run only against dev-gpu with temporary, checked workspace context.
set -euo pipefail
: "${KUBECONFIG:?temporary grant required}"
test "$(kubectl config view --minify -o jsonpath='{..namespace}')" = dev-gpu
d=experiments/astra/evidence
kubectl exec deploy/qwen4radpi512 -- sh -c 'cat /deployment/qwen4radpi512.yaml; cat /sys/class/drm/card*/device/mem_info_vram_total; cat /sys/class/drm/card*/device/mem_info_vram_used; sha256sum /opt/radiance/bin/radiance' > "$d/live.txt"
kubectl logs deploy/qwen4radpi512 |grep -E '^I (device: AQL|media: images|model .*loaded on card|checkpoint slots:|kv tiers:|prefix cache:)' >>"$d/live.txt"
kubectl get pod -o json |python3 -c 'import json,sys; print(json.dumps([dict(node=p["spec"]["nodeName"],image=c["image"],id=c["imageID"],ready=c["ready"]) for p in json.load(sys.stdin)["items"] for c in p["status"]["containerStatuses"]],indent=2))' > "$d/images.json"
python3 experiments/astra/router.py > "$d/handback.json"
