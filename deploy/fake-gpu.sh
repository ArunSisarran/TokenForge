#!/usr/bin/env bash
# Make a kind worker look like a GPU node: advertise one nvidia.com/gpu (an extended
# resource the scheduler counts, with no real device behind it) and add the taint GPU
# nodes usually carry, so only pods that tolerate it land there.
# Pick a node that holds no node-local volume: a tainted node can't take back such pods.
#
#     bash deploy/fake-gpu.sh [node] [gpus]      # default: tokenforge-worker, 1 GPU
set -euo pipefail
NODE=${1:-tokenforge-worker}
GPUS=${2:-1}
kubectl patch node "$NODE" --subresource=status --type=json \
  -p '[{"op": "add", "path": "/status/capacity/nvidia.com~1gpu", "value": "'"$GPUS"'"}]'
kubectl taint node "$NODE" nvidia.com/gpu=present:NoSchedule --overwrite
kubectl wait node "$NODE" --for=jsonpath='{.status.allocatable.nvidia\.com/gpu}'="$GPUS" --timeout 60s
