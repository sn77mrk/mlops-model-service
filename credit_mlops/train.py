"""Train, track in MLflow, register as `challenger`.   python -m credit_mlops.train --tracking-uri sqlite:///mlflow.db"""
from __future__ import annotations
import argparse
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CAT, FEATURES, NUM, TARGET, make_loans
from .monitoring.drift import build_profile

MODEL_NAME = "credit-default"
# MLflow >= 3.x stores sklearn models with skops (not pickle) and refuses types it does not know. HistGradientBoosting trees
# are reviewed here: loading a tampered file could crash the process, so only load models from your own registry.
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def build_pipeline(seed: int = 0, max_iter: int = 200, max_depth: int | None = 4, learning_rate: float = 0.08) -> Pipeline:
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth, learning_rate=learning_rate, random_state=seed)
    return Pipeline([("prep", pre), ("clf", clf)])


def evaluate(model, df: pd.DataFrame) -> dict:
    p = model.predict_proba(df[FEATURES])[:, 1]
    return {"roc_auc": float(roc_auc_score(df[TARGET], p)), "brier": float(brier_score_loss(df[TARGET], p)),
            "avg_precision": float(average_precision_score(df[TARGET], p))}


def train(tracking_uri: str, experiment: str = "credit-default", n: int = 20000, seed: int = 0, **params) -> dict:
    """Fit on synthetic data, log params / metrics / model / reference profile, register the model and tag it `challenger`."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    df = make_loans(n, seed=seed)
    tr, va = train_test_split(df, test_size=0.25, random_state=seed, stratify=df[TARGET])
    pipe = build_pipeline(seed=seed, **params).fit(tr[FEATURES], tr[TARGET])
    metrics = evaluate(pipe, va)
    scores = pipe.predict_proba(tr[FEATURES])[:, 1]
    profile = build_profile(tr[FEATURES], scores)
    with mlflow.start_run(run_name=f"gbm-n{n}-seed{seed}") as run:
        mlflow.log_params({"n_rows": n, "seed": seed, "model": "HistGradientBoosting", **params})
        mlflow.log_metrics({f"valid_{k}": v for k, v in metrics.items()})
        mlflow.log_metric("train_default_rate", float(tr[TARGET].mean()))
        mlflow.log_dict(profile, "reference_profile.json")
        sig = infer_signature(tr[FEATURES].head(50), pipe.predict_proba(tr[FEATURES].head(50)))
        info = mlflow.sklearn.log_model(pipe, name="model", signature=sig, input_example=tr[FEATURES].head(3),
                                        registered_model_name=MODEL_NAME,
                                        skops_trusted_types=TRUSTED_TYPES)
    client = MlflowClient()
    version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'") if v.run_id == run.info.run_id)
    client.set_registered_model_alias(MODEL_NAME, "challenger", str(version))
    return {"run_id": run.info.run_id, "version": version, "metrics": metrics, "model_uri": info.model_uri}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-iter", type=int, default=200)
    a = ap.parse_args()
    r = train(a.tracking_uri, n=a.n, seed=a.seed, max_iter=a.max_iter)
    print(f"registered {MODEL_NAME} v{r['version']} as challenger; valid AUC={r['metrics']['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
