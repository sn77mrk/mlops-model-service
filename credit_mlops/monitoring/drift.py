"""Data and prediction drift: Population Stability Index (PSI) and the KS statistic against a profile saved at training time.

Rule of thumb used here: PSI < 0.1 stable, 0.1-0.2 warning, >= 0.2 alert. Windows with fewer than `min_rows` rows are not judged.
    python -m credit_mlops.monitoring.drift --log logs/predictions.jsonl --profile release/reference_profile.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..data import CAT, NUM

EPS = 1e-4
ORDER = {"ok": 0, "warn": 1, "alert": 2}


def _props(counts: np.ndarray) -> np.ndarray:
    p = counts / max(counts.sum(), 1)
    return np.clip(p, EPS, None)


def _bin_counts(values: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.bincount(np.digitize(values, edges), minlength=len(edges) + 1)


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = _props(np.asarray(ref, float)), _props(np.asarray(cur, float))
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _numeric_profile(values: np.ndarray, n_bins: int, sample: int, seed: int = 0) -> dict:
    edges = sorted(set(np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1]).tolist()))
    counts = _bin_counts(values, edges)
    rng = np.random.default_rng(seed)
    pick = rng.choice(values, size=min(sample, len(values)), replace=False)
    return {"edges": edges, "counts": counts.tolist(), "sample": pick.tolist()}


def build_profile(X: pd.DataFrame, scores: np.ndarray, n_bins: int = 10, sample: int = 1000) -> dict:
    return {"n": int(len(X)),
            "numeric": {c: _numeric_profile(X[c].to_numpy(float), n_bins, sample) for c in NUM},
            "categorical": {c: X[c].value_counts().to_dict() for c in CAT},
            "score": _numeric_profile(np.asarray(scores, float), n_bins, sample)}


def _status(p: float, warn: float, alert: float) -> str:
    return "alert" if p >= alert else "warn" if p >= warn else "ok"


def check(profile: dict, X: pd.DataFrame, scores: np.ndarray | None = None, min_rows: int = 200,
          psi_warn: float = 0.1, psi_alert: float = 0.2) -> dict:
    """Compare a window of production requests with the training profile."""
    rep: dict = {"n": int(len(X)), "features": {}, "status": "ok"}
    if len(X) < min_rows:
        rep["status"] = "insufficient_data"
        rep["message"] = f"only {len(X)} rows, need at least {min_rows}"
        return rep

    def one_numeric(name: str, ref: dict, values: np.ndarray) -> None:
        p = psi(np.array(ref["counts"]), _bin_counts(values, ref["edges"]))
        ks = float(ks_2samp(np.array(ref["sample"]), values).statistic)
        rep["features"][name] = {"psi": round(p, 4), "ks": round(ks, 4), "status": _status(p, psi_warn, psi_alert)}

    for c in NUM:
        one_numeric(c, profile["numeric"][c], X[c].to_numpy(float))
    for c in CAT:
        ref = profile["categorical"][c]
        cats = sorted(set(ref) | set(X[c].unique()))
        p = psi(np.array([ref.get(k, 0) for k in cats], float), X[c].value_counts().reindex(cats, fill_value=0).to_numpy(float))
        rep["features"][c] = {"psi": round(p, 4), "ks": None, "status": _status(p, psi_warn, psi_alert)}
    if scores is not None:
        one_numeric("score", profile["score"], np.asarray(scores, float))
    rep["status"] = max((f["status"] for f in rep["features"].values()), key=ORDER.get)
    return rep


def to_markdown(rep: dict) -> str:
    lines = [f"# Drift report ({rep['n']} requests): **{rep['status']}**", ""]
    if "message" in rep:
        return "\n".join(lines + [rep["message"]]) + "\n"
    lines += ["| feature | PSI | KS | status |", "|---|---|---|---|"]
    for k, v in sorted(rep["features"].items(), key=lambda kv: -kv[1]["psi"]):
        lines.append(f"| {k} | {v['psi']} | {v['ks'] if v['ks'] is not None else '-'} | {v['status']} |")
    return "\n".join(lines) + "\n"


def load_window(log_path: str | Path, last: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    rows = [json.loads(l) for l in Path(log_path).read_text().splitlines() if l.strip()]
    df = pd.DataFrame([{**r["features"], "score": r["score"]} for r in rows])
    if last:
        df = df.tail(last)
    return df.drop(columns=["score"]), df["score"].to_numpy(float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--last", type=int, default=None, help="only the last N requests")
    ap.add_argument("--out", default=None, help="write the markdown report here")
    a = ap.parse_args()
    X, s = load_window(a.log, a.last)
    rep = check(json.loads(Path(a.profile).read_text()), X, s)
    md = to_markdown(rep)
    print(md)
    if a.out:
        Path(a.out).write_text(md)
    sys.exit(2 if rep["status"] == "alert" else 0)


if __name__ == "__main__":
    main()
