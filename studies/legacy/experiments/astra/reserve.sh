#!/bin/bash
# Run in an approved task shell with stdin kept open. The watchdog returns the router even on EOF.
set -euo pipefail
cd "$(dirname "$0")"
: "${KUBECONFIG:?use the temporary one-hour dev-gpu grant}"
test "$(kubectl config view --minify -o jsonpath='{..namespace}')" = dev-gpu
pod="${1:?provide unique astra- pod name}"
[[ $pod == astra-* ]]
work=$(mktemp -d /srv/media0/migration/astra/controller.XXXXXX)
echo "$work"
python3 pod.py serve "$pod" > "$work/pod.json"
test ! -e "$work/started"
kubectl create --dry-run=client -f "$work/pod.json" -o name
for i in 1 2; do
  test -z "$(ss -Hnt state established '( sport = :8098 )')"
  kubectl exec deploy/qwen4radpi512 -- curl -fsS http://127.0.0.1:18105/metrics | awk '/^vllm:num_requests_(running|waiting)\{/{print; n++;busy+=$NF}END{exit(n!=2 || busy!=0)}'
  sleep 3
done
created=0
handback(){
  trap - EXIT
  set +e
  if [[ -n ${forward:-} ]]; then kill "$forward" 2>/dev/null; fi
  if [[ "$created" == 1 ]]; then
    kubectl delete pod "$pod" --ignore-not-found --wait=true --timeout=90s
  fi
  kubectl scale deploy/llama-router --replicas=1
  kubectl rollout status deployment/llama-router --timeout=120s
  echo 'router restored, verify /running'
}
trap handback EXIT
trap 'exit 1' INT TERM HUP
kubectl scale deploy/llama-router --current-replicas=1 --replicas=0
kubectl rollout status deployment/llama-router --timeout=120s
for i in {1..60}; do
  test -z "$(kubectl get pods --field-selector='status.phase!=Succeeded,status.phase!=Failed' -o name)" && break
  sleep 1
done
test -z "$(kubectl get pods --field-selector='status.phase!=Succeeded,status.phase!=Failed' -o name)"
kubectl get deploy -o json |python3 -c 'import json,sys;assert all(r["spec"]["replicas"]==0 for r in json.load(sys.stdin)["items"])'
kubectl create -f "$work/pod.json"
created=1
kubectl wait --for=condition=Ready "pod/$pod" --timeout=100s
kubectl port-forward "pod/$pod" 28105:18105 --address 127.0.0.1 > "$work/forward.log" 2>&1 &
forward=$!
sed 's@model: /models/.*@model: /tmp/astra.rad@' isolated.yaml | kubectl exec -i "$pod" -c serve -- sh -c 'cat > /tmp/test.yaml'
echo 'reserved'
# Commands in a second shell. The reservation is never automatically extended.
read -r -t 2280 command || exit 1
test "$command" = release
