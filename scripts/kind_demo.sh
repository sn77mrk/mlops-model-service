#!/usr/bin/env bash
# Optional: run the Kubernetes manifests on a local kind cluster (needs Docker + kind + kubectl: brew install kind kubectl)
set -euo pipefail
cd "$(dirname "$0")/.."
command -v kind >/dev/null && command -v kubectl >/dev/null || { echo "brew install kind kubectl"; exit 1; }
kind get clusters | grep -q '^mlops$' || kind create cluster --name mlops
docker build --provenance=false --sbom=false -t credit-scoring:local .
kind load docker-image credit-scoring:local --name mlops || {
  echo 'docker-image load failed (containerd image store); retrying through an archive'
  docker save credit-scoring:local -o /tmp/credit-scoring.tar && kind load image-archive /tmp/credit-scoring.tar --name mlops
}
kubectl apply -f k8s/
kubectl rollout status deployment/credit-scoring --timeout=180s
kubectl get pods,svc,hpa | tee results/KIND.txt
kubectl port-forward svc/credit-scoring 8080:80 >/dev/null 2>&1 &
PF=$!; trap 'kill $PF 2>/dev/null || true' EXIT; sleep 3
source .venv/bin/activate
PYTHONPATH=. python scripts/smoke_container.py http://localhost:8080 | tee -a results/KIND.txt
echo "Delete the cluster when done: kind delete cluster --name mlops"
