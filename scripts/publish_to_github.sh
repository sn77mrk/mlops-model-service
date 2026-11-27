#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .git ] || git init -q -b main
git add -A
git commit -q -m "MLOps model service: MLflow registry, FastAPI serving, drift monitoring, champion/challenger, Docker, k8s" || true
gh repo view sn77mrk/mlops-model-service >/dev/null 2>&1 || gh repo create sn77mrk/mlops-model-service --public --source=. --remote=origin
git remote get-url origin >/dev/null 2>&1 || git remote add origin https://github.com/sn77mrk/mlops-model-service.git
git push -u origin main
