#!/usr/bin/env bash
# Install or update the llm-d router (v1.0.0, standalone mode) in the kind cluster.
# Its Helm chart isn't published to a registry, so fetch it from the repo at the tag.
#
#     bash deploy/router.sh                                  # default profile (prefix-aware)
#     bash deploy/router.sh -f deploy/router-load-only.yaml  # without the prefix-cache scorer
set -euo pipefail
TAG=v1.0.0
GIE=v1.6.2   # the Gateway API Inference Extension release llm-d router v1.0.0 is built on
kubectl apply --server-side -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/$GIE/manifests.yaml" > /dev/null
src=$(mktemp -d); trap 'rm -rf "$src"' EXIT
git clone -q --depth 1 --branch "$TAG" https://github.com/llm-d/llm-d-router.git "$src" 2> /dev/null
helm dependency build "$src/config/charts/llm-d-router-standalone" > /dev/null
helm upgrade --install tfr "$src/config/charts/llm-d-router-standalone" --reset-values \
  -f deploy/router-values.yaml "$@" --wait --timeout 5m
kubectl rollout status deploy/tfr-epp --timeout 3m
