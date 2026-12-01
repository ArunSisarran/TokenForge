#!/usr/bin/env bash
# TokenForge Phase 7, chaos test: crash one component at a time (force-kill, no graceful
# shutdown, the busiest matching pod) during steady load through the llm-d router, and
# record when each crash happened. Then bench/chaos_report.py lines the failed requests up against the crashes.
#
# Run from the repo root with the venv active (router installed, 4 fake GPUs):
#     bash bench/chaos.sh
set -euo pipefail
LABEL=${LABEL:-k8s-chaos-l4sim}
ulimit -n 4096

helm upgrade tf deploy/helm/tokenforge --reset-values --set engine.gpus=1 --set engine.replicas=4 \
  --set gateway.upstreamUrl=http://tfr-epp:8081 --force-conflicts --wait --timeout 8m > /dev/null
kubectl rollout status deploy/tf-gateway --timeout 3m > /dev/null
sleep 10
key=$(kubectl exec deploy/tf-gateway -- python -m gateway.keys create "$LABEL" --rpm 1000000 --tpm 1000000000)

events=bench/results/$LABEL-events.csv
echo "t_unix,target,pod" > "$events"
busiest() {  # label selector: the matching pod with the most work in flight right now
  local pods; pods=$(kubectl get pods -l "$1" -o jsonpath='{.items[*].metadata.name}')
  [ "$(wc -w <<< "$pods")" -gt 1 ] || { echo "$pods"; return; }
  case $1 in
    app.kubernetes.io/name=gateway)  # open client connections on :8080 (0x1F90), counted from the pod's own /proc
      for p in $pods; do
        echo "$(kubectl exec "$p" -- python -c 'print(sum(1 for l in list(open("/proc/net/tcp"))[1:] if l.split()[1].endswith(":1F90") and l.split()[3] == "01"))') $p"
      done ;;
    app.kubernetes.io/name=engine)   # running requests, from each engine's /metrics (its image has no shell)
      for p in $pods; do
        ip=$(kubectl get pod "$p" -o jsonpath='{.status.podIP}')
        echo "$(kubectl exec deploy/tf-gateway -- python -c "import re, urllib.request; t = urllib.request.urlopen('http://$ip:8000/metrics').read().decode(); print(int(float(re.search(r'^vllm:num_requests_running\S* (\S+)', t, re.M).group(1))))") $p"
      done ;;
    *) for p in $pods; do echo "0 $p"; done ;;  # no load signal: any one of them
  esac | sort -rn | head -1 | cut -d' ' -f2
}

crash() {  # label selector, description: force-kill the busiest matching pod now
  local pod; pod=$(busiest "$1")
  echo "$(date +%s),$2,$pod" >> "$events"
  kubectl delete pod "$pod" --grace-period=0 --force > /dev/null 2>&1
  echo "  crashed $2 ($pod)"
}

python bench/loadgen.py --url http://localhost:8080 --workload bench/workloads/multi_prefix.jsonl --model qwen3-8b \
  --concurrency 16 --num-requests 1000 --ignore-eos --api-key "$key" --label "$LABEL" | sed -n '/conc /,$p' &
load=$!
sleep 30;  crash app.kubernetes.io/name=engine  "engine pod"
sleep 45;  crash app.kubernetes.io/name=redis   "redis"
sleep 45;  crash llm-d-router-gateway=tfr-epp          "router"
sleep 45;  crash app.kubernetes.io/name=gateway "gateway pod"
wait $load
echo "Events: $events"
