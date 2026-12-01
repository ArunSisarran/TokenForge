#!/usr/bin/env bash
# TokenForge final RunPod session: the two open questions that need real vLLM.
#   A. The rare 502s: idle-connection probe through the cluster's gateway with the old (5 s)
#      and new (4 s) upstream keep-alive limit, alternated, 2 rounds.
#   B. Why TTFT was lower through the gateway than direct (Phases 4-5): loadgen from this
#      laptop and from a pod inside the cluster, each direct to vLLM and through the
#      gateway, alternated, 2 rounds.
# Creates the RunPod pod, deletes it on any exit (even Ctrl-C), and switches the cluster
# back to the simulator. Laptop-side setup happens before the pod exists (not billed).
#
# Run from the repo root with the venv active and the kind cluster up:
#     RUNPOD_API_KEY=<key> VOL=<volume id> DC=<dataCenter> GPU_ID="<L4 id>" bash bench/final_runpod.sh
set -euo pipefail
: "${RUNPOD_API_KEY:?}" "${VOL:?}" "${DC:?}" "${GPU_ID:?}"
API=${RUNPOD_API:-https://api.runpod.io/v2}
CONC=${CONC:-1 8 32 64}
ROUNDS=${ROUNDS:-2}
PROBE=(--workers "${PROBE_WORKERS:-16}" --requests "${PROBE_REQUESTS:-25}")
H="Authorization: Bearer $RUNPOD_API_KEY"
VLLM_KEY=$(openssl rand -hex 24)
LOAD=(--model qwen3-8b --concurrency $CONC --num-requests 32 --min-rounds 4 --ignore-eos
      --max-tokens-cap 256 --gpu-cost-per-hour 0.70
      --extra-body '{"chat_template_kwargs": {"enable_thinking": false}}')
ulimit -n 4096

echo "=== laptop setup (before the GPU pod exists)"
docker build -q --target gateway -t tokenforge-gateway:dev gateway/ > /dev/null
kind load docker-image tokenforge-gateway:dev --name tokenforge > /dev/null
kubectl create configmap bench-files --from-file=bench/loadgen.py --from-file=bench/workloads/chat.jsonl \
  --dry-run=client -o yaml | kubectl apply --server-side -f - > /dev/null  # the 853 KB workload is too big for client-side apply
kubectl delete pod bench-runner --ignore-not-found --wait > /dev/null
kubectl apply -f deploy/bench-runner.yaml > /dev/null
kubectl wait --for=condition=Ready pod/bench-runner --timeout 3m > /dev/null

body=$(VLLM_KEY=$VLLM_KEY python3 -c '
import json, os
print(json.dumps({
    "name": "tokenforge-final", "image": "vllm/vllm-openai:v0.34.0", "cloud": "SECURE",
    "gpu": {"id": os.environ["GPU_ID"], "count": 1}, "dataCenterIds": [os.environ["DC"]],
    "mounts": {"network": [{"volumeId": os.environ["VOL"], "path": "/workspace"}]},
    "ports": ["8000/tcp"], "disk": 20, "env": {"VLLM_API_KEY": os.environ["VLLM_KEY"]},
    "args": "/workspace/models/Qwen3-8B-W4A16-G128 --served-model-name qwen3-8b --host 0.0.0.0"
            " --port 8000 --gpu-memory-utilization 0.85 --max-model-len 4096"
            " --no-enable-prefix-caching --kv-cache-dtype fp8"}))')
POD_ID=$(curl -sf -X POST "$API/pods" -H "$H" -H 'Content-Type: application/json' -d "$body" \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
echo "=== created pod $POD_ID (billing has started)"

cleanup() {
  curl -s -o /dev/null -w "=== pod $POD_ID deleted: HTTP %{http_code} (expect 204)\n" -X DELETE -H "$H" "$API/pods/$POD_ID"
  kubectl delete pod bench-runner --ignore-not-found --wait=false > /dev/null
  helm upgrade tf deploy/helm/tokenforge --reset-values --force-conflicts --wait --timeout 6m > /dev/null \
    && echo "=== cluster back on the simulator"
}
trap cleanup EXIT
trap 'exit 130' INT TERM  # Ctrl-C or kill becomes a normal exit, so cleanup always runs

echo "=== waiting for the pod's public port (max 15 min)"
for i in $(seq 90); do
  # Prints ip:port once mapped, nothing while starting (or on an API hiccup); fails if the pod died.
  if ! POD=$(curl -s -H "$H" "$API/pods/$POD_ID" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    sys.exit(0)
if d.get("status") in ("ERROR", "EXITED", "TERMINATED"):
    sys.exit("!!! pod status " + d["status"])
m = [p for p in ((d.get("runtime") or {}).get("ports") or []) if p["private"] == 8000]
print("%s:%s" % (m[0]["ip"], m[0]["public"]) if m else "")'); then exit 1; fi
  [ -n "$POD" ] && break
  sleep 10
done
[ -n "${POD:-}" ] || { echo "!!! the pod never got a public port"; exit 1; }
echo "=== pod at $POD; waiting for vLLM (max 15 min)"
for i in $(seq 90); do curl -sf "http://$POD/health" > /dev/null && break; sleep 10; done
curl -sf "http://$POD/health" > /dev/null || { echo "!!! vLLM never became healthy"; exit 1; }
code=$(curl -s -o /dev/null -w "%{http_code}" "http://$POD/v1/models")
[ "$code" = 401 ] || { echo "!!! the pod answered $code without a key: it is open to the internet"; exit 1; }

gateway_on_pod() {  # upstream keep-alive seconds: point the cluster's gateway at the pod
  helm upgrade tf deploy/helm/tokenforge --reset-values --force-conflicts --set engine.mode=external \
    --set engine.external.ip="${POD%:*}" --set engine.external.port="${POD#*:}" \
    --set-string engine.apiKey="$VLLM_KEY" --set-string gateway.upstreamKeepaliveSeconds="$1" \
    --wait --timeout 6m > /dev/null
  kubectl rollout restart deploy/tf-gateway > /dev/null  # pick up the freshly loaded image
  kubectl rollout status deploy/tf-gateway --timeout 3m > /dev/null
  sleep 10  # "ready" isn't "routable" (Phase 5, piece 2)
  KEY=$(kubectl exec deploy/tf-gateway -- python -m gateway.keys create "final-$1-$RANDOM" --rpm 1000000 --tpm 1000000000)
}

echo "=== A: idle-connection probe, upstream keep-alive 5 s (old) vs 4 s (new)"
for r in $(seq "$ROUNDS"); do
  for ka in 5 4; do
    gateway_on_pod $ka
    python bench/idle_probe.py --url http://localhost:8080 --api-key "$KEY" "${PROBE[@]}" --label "final-idle-ka$ka-r$r"
  done
done

echo "=== B: laptop vs in-cluster client, direct vs through the gateway"
gateway_on_pod 4
for r in $(seq "$ROUNDS"); do
  echo "--- round $r: laptop, direct"
  python bench/loadgen.py --url "http://$POD" --api-key "$VLLM_KEY" --workload bench/workloads/chat.jsonl \
    --label "final-laptop-direct-r$r-l4" "${LOAD[@]}" | sed -n '/conc /,/^$/p'
  echo "--- round $r: laptop, through the gateway"
  python bench/loadgen.py --url http://localhost:8080 --api-key "$KEY" --workload bench/workloads/chat.jsonl \
    --label "final-laptop-gateway-r$r-l4" "${LOAD[@]}" | sed -n '/conc /,/^$/p'
  echo "--- round $r: in-cluster pod, direct"
  kubectl exec bench-runner -- python /bench/loadgen.py --url "http://$POD" --api-key "$VLLM_KEY" \
    --workload /bench/chat.jsonl --out-dir /tmp/results --label "final-incluster-direct-r$r-l4" "${LOAD[@]}" \
    | sed -n '/conc /,/^$/p'
  echo "--- round $r: in-cluster pod, through the gateway"
  kubectl exec bench-runner -- python /bench/loadgen.py --url http://tf-gateway:8080 --api-key "$KEY" \
    --workload /bench/chat.jsonl --out-dir /tmp/results --label "final-incluster-gateway-r$r-l4" "${LOAD[@]}" \
    | sed -n '/conc /,/^$/p'
done
tmp=$(mktemp -d); kubectl cp bench-runner:/tmp/results "$tmp" > /dev/null && mv "$tmp"/*.json bench/results/
echo "=== benchmarks done; results in bench/results/final-*"
