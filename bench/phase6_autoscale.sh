#!/usr/bin/env bash
# TokenForge Phase 6, piece 2: autoscaling under a load step. Starts the engine at one
# replica with KEDA enabled, then runs chat load at c=8 -> 48 -> 6 (~3-4 min each) through
# the llm-d router while recording the engine's desired and ready replica counts.
#
# Run from the repo root with the venv active, after deploy/autoscaling.sh and
# deploy/router.sh (and deploy/fake-gpu.sh with 4 GPUs):
#     bash bench/phase6_autoscale.sh
set -euo pipefail
LABEL=${LABEL:-k8s-autoscale-l4sim}
ulimit -n 4096

helm upgrade tf deploy/helm/tokenforge --reset-values --set engine.gpus=1 \
  --set engine.autoscaling.enabled=true --set gateway.upstreamUrl=http://tfr-epp:8081 \
  --wait --timeout 8m > /dev/null
echo "=== waiting for the engine to settle at 1 ready replica"
until [ "$(kubectl get deploy tf-engine -o jsonpath='{.status.readyReplicas}')" = 1 ] && \
      [ "$(kubectl get deploy tf-engine -o jsonpath='{.status.replicas}')" = 1 ]; do sleep 5; done
key=$(kubectl exec deploy/tf-gateway -- python -m gateway.keys create "$LABEL" --rpm 1000000 --tpm 1000000000)

csv=bench/results/$LABEL-replicas.csv
echo "t_unix,desired,ready" > "$csv"
( while true; do
    echo "$(date +%s),$(kubectl get deploy tf-engine -o jsonpath='{.spec.replicas},{.status.readyReplicas}')" >> "$csv"
    sleep 5
  done ) &
poller=$!
trap 'kill $poller 2> /dev/null' EXIT

python bench/loadgen.py --url http://localhost:8080 --workload bench/workloads/chat.jsonl --model qwen3-8b \
  --concurrency 8 48 6 --min-rounds 40 --ignore-eos --max-tokens-cap 256 --api-key "$key" --label "$LABEL" \
  | sed -n '/conc /,$p'
sleep 180  # keep recording while KEDA scales back down
echo "Replica log: $csv"
