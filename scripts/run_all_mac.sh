#!/usr/bin/env bash
# macOS: tests -> demo (train, promote, serve over HTTP, drift, champion/challenger) -> Docker image smoke test -> results/
#   bash scripts/run_all_mac.sh        (first run 3-6 min)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(command -v python3.12 || command -v python3.11 || command -v python3)
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
export PYTHONFAULTHANDLER=1 PYTHONPATH=.
mkdir -p results logs
echo "==> pytest"; python -m pytest -q
echo "==> demo over HTTP (writes results/DEMO.md)"; python scripts/demo.py
echo "==> export champion into release/"; python scripts/export_release.py
if docker info >/dev/null 2>&1; then
  echo "==> docker build + smoke test"
  docker build -t credit-scoring:local .
  docker rm -f credit-scoring-smoke >/dev/null 2>&1 || true
  docker run -d --name credit-scoring-smoke -p 8000:8000 credit-scoring:local >/dev/null
  trap 'docker rm -f credit-scoring-smoke >/dev/null 2>&1 || true' EXIT
  for i in $(seq 1 40); do curl -sf localhost:8000/ready >/dev/null && break; sleep 1; done
  python scripts/smoke_container.py http://localhost:8000 | tee results/DOCKER_SMOKE.txt
  docker image ls credit-scoring:local | tee -a results/DOCKER_SMOKE.txt
else
  echo "==> Docker is not running: skipping the container test (open -a Docker, then run again)"
fi
echo "Done. See results/DEMO.md (and results/DOCKER_SMOKE.txt)."
