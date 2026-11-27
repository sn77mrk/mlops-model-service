"""Champion / challenger promotion with a safety margin, rollback and export of the served model."""
from __future__ import annotations
import json
from pathlib import Path
import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from .train import MODEL_NAME, TRUSTED_TYPES, evaluate


def _version(client: MlflowClient, alias: str):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def promote_if_better(tracking_uri: str, holdout: pd.DataFrame, min_auc_gain: float = 0.002,
                      max_brier_worse: float = 0.002) -> dict:
    """Challenger becomes champion only if AUC improves by >= min_auc_gain and Brier does not get worse by more
    than max_brier_worse, on the same holdout. The old champion is kept under the alias `previous` for rollback."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    chal = _version(client, "challenger")
    champ = _version(client, "champion")
    if chal is None:
        return {"promoted": False, "reason": "no challenger"}
    if champ is None:
        client.set_registered_model_alias(MODEL_NAME, "champion", chal.version)
        return {"promoted": True, "reason": "first model, no champion yet", "champion_version": int(chal.version)}
    if chal.version == champ.version:
        return {"promoted": False, "reason": "challenger is already the champion", "champion_version": int(champ.version)}
    m_ch = evaluate(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@challenger"), holdout)
    m_cp = evaluate(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion"), holdout)
    gain = m_ch["roc_auc"] - m_cp["roc_auc"]
    brier_worse = m_ch["brier"] - m_cp["brier"]
    ok = gain >= min_auc_gain and brier_worse <= max_brier_worse
    out = {"promoted": ok, "auc_gain": gain, "brier_change": brier_worse, "challenger_version": int(chal.version),
           "old_champion_version": int(champ.version), "champion_version": int(champ.version),
           "challenger": m_ch, "champion": m_cp}
    if ok:
        client.set_registered_model_alias(MODEL_NAME, "previous", champ.version)
        client.set_registered_model_alias(MODEL_NAME, "champion", chal.version)
        out.update(reason="challenger is better", champion_version=int(chal.version))
    else:
        out["reason"] = (f"AUC gain {gain:+.4f} < required {min_auc_gain}" if gain < min_auc_gain
                         else f"Brier worse by {brier_worse:+.4f}")
    return out


def rollback(tracking_uri: str) -> dict:
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    prev = _version(client, "previous")
    if prev is None:
        return {"rolled_back": False, "reason": "no previous version"}
    cur = _version(client, "champion")
    client.set_registered_model_alias(MODEL_NAME, "champion", prev.version)
    if cur is not None:
        client.set_registered_model_alias(MODEL_NAME, "previous", cur.version)
    return {"rolled_back": True, "champion_version": int(prev.version)}


def export_champion(tracking_uri: str, out_dir: str | Path = "release") -> dict:
    """Write the champion model, its reference profile and its version info to a folder that is baked into / mounted
    in the serving image (the container does not need access to the MLflow server)."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "model"
    if model_dir.exists():
        import shutil; shutil.rmtree(model_dir)
    mlflow.sklearn.save_model(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion"), str(model_dir),
                              skops_trusted_types=TRUSTED_TYPES)
    profile = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/reference_profile.json")
    (out / "reference_profile.json").write_text(json.dumps(profile))
    info = {"name": MODEL_NAME, "version": int(mv.version), "run_id": mv.run_id}
    (out / "model_info.json").write_text(json.dumps(info))
    return info
