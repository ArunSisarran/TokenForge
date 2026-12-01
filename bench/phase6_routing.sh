#!/usr/bin/env bash
# TokenForge Phase 6, piece 1: cache-aware routing on the kind cluster (4 simulator
# replicas, multi_prefix workload). Three setups, one change at a time:
#   service      plain Kubernetes Service (kube-proxy picks a pod per connection)
#   router-load  llm-d router, queue + KV-utilization scorers only
#   router       llm-d router default profile (+ prefix-cache scorer)
#   router-inflight  default profile + active-request-scorer (the router's own in-flight counts)
#   router2      router-inflight with 2 all-active router replicas (each keeps its own prefix index)
# Each starts with cold caches; afterwards every engine pod's cache counters are saved.
#
# Run from the repo root with the venv active (needs deploy/fake-gpu.sh with 4 GPUs):
#     bash bench/phase6_routing.sh                 # all three
#     bash bench/phase6_routing.sh router          # just one
set -euo pipefail
CONC=${CONC:-32}
TF=(--reset-values --set engine.gpus=1 --set engine.replicas=4 --wait --timeout 8m)
ulimit -n 4096

cold_caches() {  # restart every engine pod (and the router) so no setup inherits a warm cache
  kubectl delete pod -l app.kubernetes.io/name=engine --wait=false > /dev/null
  sleep 5
  kubectl wait --for=condition=Ready pod -l app.kubernetes.io/name=engine --timeout 5m > /dev/null
  if kubectl get deploy tfr-epp > /dev/null 2>&1; then
    kubectl rollout restart deploy/tfr-epp > /dev/null && kubectl rollout status deploy/tfr-epp --timeout 3m > /dev/null
  fi
  sleep 10  # "ready" isn't "routable": let every node's kube-proxy catch up (Phase 5, piece 2)
}

engine_counters() {  # label: per-pod prefix-cache hits/queries and finished requests, as JSON
  local ips; ips=$(kubectl get pods -l app.kubernetes.io/name=engine -o jsonpath='{.items[*].status.podIP}')
  kubectl exec deploy/tf-gateway -- python -c '
import json, re, sys, urllib.request
out = {}
for ip in sys.argv[1:]:
    text = urllib.request.urlopen(f"http://{ip}:8000/metrics", timeout=5).read().decode()
    def total(name):
        return sum(float(v) for v in re.findall(rf"^{name}(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M))
    out[ip] = {"hits": total("vllm:prefix_cache_hits_total"),
               "queries": total("vllm:prefix_cache_queries_total"),
               "requests": total("vllm:request_success_total")}
print(json.dumps(out))' $ips > "bench/results/$1-engines.json"
  python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
h = sum(v["hits"] for v in d.values()); q = sum(v["queries"] for v in d.values())
print(f"    prefix-cache hit rate {h / q:.1%}; requests per replica {[int(v['"'"'requests'"'"']) for v in d.values()]}")' "bench/results/$1-engines.json"
}

run() {  # setup name
  local label=k8s-route-$1-l4sim${REP:+-rep$REP}
  echo "=== $1"
  case $1 in
    service)     helm upgrade tf deploy/helm/tokenforge "${TF[@]}" > /dev/null ;;
    router-load) bash deploy/router.sh -f deploy/router-load-only.yaml > /dev/null
                 helm upgrade tf deploy/helm/tokenforge "${TF[@]}" --set gateway.upstreamUrl=http://tfr-epp:8081 > /dev/null ;;
    router)      bash deploy/router.sh > /dev/null
                 helm upgrade tf deploy/helm/tokenforge "${TF[@]}" --set gateway.upstreamUrl=http://tfr-epp:8081 > /dev/null ;;
    router-inflight) bash deploy/router.sh -f deploy/router-inflight.yaml > /dev/null
                 helm upgrade tf deploy/helm/tokenforge "${TF[@]}" --set gateway.upstreamUrl=http://tfr-epp:8081 > /dev/null ;;
    router2)     bash deploy/router.sh -f deploy/router-inflight.yaml --set router.epp.replicas=2 \
                   --set router.epp.haMode=all-active > /dev/null
                 helm upgrade tf deploy/helm/tokenforge "${TF[@]}" --set gateway.upstreamUrl=http://tfr-epp:8081 > /dev/null ;;
    *) echo "unknown setup $1"; exit 1 ;;
  esac
  kubectl rollout status deploy/tf-gateway --timeout 3m > /dev/null
  cold_caches
  local key; key=$(kubectl exec deploy/tf-gateway -- python -m gateway.keys create "$label" --rpm 1000000 --tpm 1000000000)
  python bench/loadgen.py --url http://localhost:8080 --workload bench/workloads/multi_prefix.jsonl \
    --model qwen3-8b --concurrency $CONC --num-requests 800 --ignore-eos --api-key "$key" --label "$label" \
    | sed -n '/conc /,/^$/p'
  engine_counters "$label"
}

for s in ${*:-service router-load router router-inflight}; do run "$s"; done
