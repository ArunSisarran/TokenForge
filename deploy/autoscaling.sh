#!/usr/bin/env bash
# Install what engine autoscaling needs in the kind cluster: a minimal Prometheus (server
# only, scraping pods that carry prometheus.io/* annotations every 5 s) and KEDA.
#
#     bash deploy/autoscaling.sh
set -euo pipefail
helm upgrade --install prometheus oci://ghcr.io/prometheus-community/charts/prometheus --version 31.0.0 \
  --namespace monitoring --create-namespace --reset-values \
  --set alertmanager.enabled=false --set kube-state-metrics.enabled=false \
  --set prometheus-node-exporter.enabled=false --set prometheus-pushgateway.enabled=false \
  --set server.persistentVolume.enabled=false \
  --set server.global.scrape_interval=5s --set server.global.scrape_timeout=4s \
  --set server.global.evaluation_interval=5s \
  --wait --timeout 5m
helm repo add kedacore https://kedacore.github.io/charts > /dev/null
helm repo update kedacore > /dev/null
helm upgrade --install keda kedacore/keda --version 2.21.1 --namespace keda --create-namespace \
  --reset-values --wait --timeout 5m
kubectl get svc -n monitoring prometheus-server
