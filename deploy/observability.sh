#!/usr/bin/env bash
# Install Grafana (with the Prometheus data source and the TokenForge dashboard already
# loaded) and Jaeger in the kind cluster. Needs deploy/autoscaling.sh (Prometheus) first.
#
#     bash deploy/observability.sh
#     kubectl port-forward -n monitoring svc/grafana 3000:80     # http://localhost:3000
#     kubectl port-forward -n monitoring svc/jaeger 16686:16686  # http://localhost:16686
set -euo pipefail
kubectl apply -f deploy/jaeger.yaml > /dev/null
helm repo add grafana-community https://grafana-community.github.io/helm-charts > /dev/null
helm repo update grafana-community > /dev/null
# Anonymous viewing is on because this cluster is only reachable from this laptop.
helm upgrade --install grafana grafana-community/grafana --version 14.7.0 --namespace monitoring \
  --reset-values -f - --set-file 'dashboards.tokenforge.tokenforge.json=deploy/grafana/tokenforge.json' \
  --wait --timeout 5m > /dev/null <<'VALUES'
grafana.ini:
  auth.anonymous: {enabled: true, org_role: Viewer}
datasources:
  datasources.yaml:
    apiVersion: 1
    datasources:
      - {name: Prometheus, uid: prometheus, type: prometheus, url: "http://prometheus-server.monitoring.svc", isDefault: true}
dashboardProviders:
  dashboardproviders.yaml:
    apiVersion: 1
    providers:
      - {name: tokenforge, folder: TokenForge, type: file, options: {path: /var/lib/grafana/dashboards/tokenforge}}
VALUES
kubectl rollout status -n monitoring deploy/jaeger --timeout 3m > /dev/null
echo "Grafana admin password: kubectl get secret -n monitoring grafana -o jsonpath='{.data.admin-password}' | base64 -d"
