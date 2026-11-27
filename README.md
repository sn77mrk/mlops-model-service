# mlops-model-service

A small but complete model lifecycle for a credit-default classifier: **train → register → promote → serve → monitor → retrain → decide**.
The data is synthetic (generated in `credit_mlops/data.py`); the point is the engineering around the model.

```
train.py ──► MLflow tracking + registry (sqlite) ──► alias `challenger`
                         │  promote_if_better (holdout AUC/Brier + margin)
                         ▼
                 alias `champion` ──► export_champion ──► release/ ──► Docker image ──► FastAPI (/predict /metrics)
                                                                              │ JSONL request log
                                                          drift.py (PSI + KS vs. training profile) ◄──┘
```

## What is in it
| Part | Where | Notes |
|---|---|---|
| Training + experiment tracking | `credit_mlops/train.py` | HistGradientBoosting pipeline; params, metrics and a reference profile logged to MLflow; model registered |
| Model registry workflow | `credit_mlops/registry.py` | aliases `challenger` / `champion` / `previous`; promotion only if AUC gain ≥ 0.002 and Brier not worse; `rollback`; `export_champion` |
| Serving | `credit_mlops/serve/app.py` | FastAPI, Pydantic validation (422 on bad input), `/health`, `/ready`, `/predict`, Prometheus `/metrics`, JSONL request log |
| Drift monitoring | `credit_mlops/monitoring/drift.py` | PSI and KS per feature and for the score vs. the training profile; ok / warn (0.1) / alert (0.2); CLI exits 2 on alert |
| Packaging | `Dockerfile`, `docker-compose.yml` | non-root user, healthcheck |
| Kubernetes | `k8s/` | Deployment (2 replicas, rolling update, probes, limits), Service, HPA; `scripts/kind_demo.sh` runs it on a local kind cluster |
| CI | `.github/workflows/ci.yml` | tests, demo, image build and container smoke test |

## Run it
```bash
bash scripts/run_all_mac.sh     # tests, HTTP demo, docker build + smoke test  -> results/DEMO.md
bash scripts/kind_demo.sh       # optional: Kubernetes on kind
```
`results/DEMO.md` is produced by a real run: a real uvicorn server receives 1,500 normal and 1,500 shifted requests, the drift report is generated from the request log, and a retrained challenger is compared with the champion.

## Honest status
| Item | Status |
|---|---|
| 26 pytest tests (training, registry, API, drift) | passing on macOS (Python 3.12) and in the sandbox; CI result: see the Actions tab |
| Serving + drift demo over real HTTP | run, output in `results/DEMO.md` |
| Docker image | built and smoke-tested on macOS (Docker Desktop): 50 predictions, invalid payload gives 422, `/metrics` works; output in `results/DOCKER_SMOKE.txt`. Image is large (1.4 GB on disk) because MLflow is installed in it |
| Kubernetes manifests | applied to a local kind cluster (2 replicas rolled out and Running, 50 predictions through the Service via port-forward; output in `results/KIND.txt`). Not applied to any cloud cluster. The HPA is created but shows `<unknown>` CPU because kind has no metrics-server, so autoscaling itself was not exercised |
| Production use | none: synthetic data, no auth, no real traffic |

## Design notes
- **Promotion rule**: a challenger must beat the champion on a fixed holdout by a margin, otherwise the registry stays unchanged. In the demo, v2 gained +0.0004 AUC and was correctly *not* promoted.
- **Serialization**: models are stored with `skops` instead of pickle; trusted types are listed explicitly in `train.py`.
- **Drift is measured on the request log**, not on labels: labels arrive late in credit, so input and score drift are the early warning.
