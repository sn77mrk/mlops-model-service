"""End-to-end demo over real HTTP: train -> promote -> export -> serve with uvicorn -> normal traffic, then drifted traffic ->
drift reports -> retrain -> champion/challenger decision.  Writes results/DEMO.md.   python scripts/demo.py"""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from credit_mlops.data import FEATURES, make_loans
from credit_mlops.monitoring.drift import check, load_window, to_markdown
from credit_mlops.registry import export_champion, promote_if_better
from credit_mlops.train import train


def send(base: str, df, n: int) -> list[float]:
    out = []
    with httpx.Client(base_url=base, timeout=10) as c:
        for row in df.head(n)[FEATURES].to_dict("records"):
            out.append(c.post("/predict", json=row).json()["default_probability"])
    return out


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="mlops-demo-"))
    uri = f"sqlite:///{work}/mlflow.db"
    holdout = make_loans(10000, seed=999)
    md = ["# MLOps demo run", ""]

    v1 = train(uri, n=20000, seed=0, max_iter=150)
    d1 = promote_if_better(uri, holdout)
    md += ["## 1. First model", "", f"- v{v1['version']} validation AUC {v1['metrics']['roc_auc']:.4f}, Brier {v1['metrics']['brier']:.4f}",
           f"- promotion: {d1['reason']} (champion = v{d1['champion_version']})", ""]
    release = work / "release"
    export_champion(uri, release)

    log = work / "predictions.jsonl"
    env = {**os.environ, "MODEL_PATH": str(release / "model"), "PREDICTION_LOG": str(log)}
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "credit_mlops.serve.app:create_app", "--factory", "--port", "8765",
                            "--log-level", "warning"], env=env, cwd=ROOT)
    base = "http://127.0.0.1:8765"
    try:
        for _ in range(60):
            try:
                if httpx.get(base + "/ready", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        profile = json.loads((release / "reference_profile.json").read_text())

        send(base, make_loans(1500, seed=11), 1500)
        X, s = load_window(log)
        rep_ok = check(profile, X, s)
        md += ["## 2. Normal traffic (1,500 requests over HTTP)", "", to_markdown(rep_ok)]

        n_before = len(X)
        send(base, make_loans(1500, seed=12, drift=1.0), 1500)
        Xd, sd = load_window(log, last=1500)
        rep_bad = check(profile, Xd, sd)
        md += ["## 3. Population shifts (next 1,500 requests: lower income, higher DTI, more delinquencies)", "", to_markdown(rep_bad)]
        metrics = httpx.get(base + "/metrics").text
        count_200 = [l for l in metrics.splitlines() if l.startswith('scoring_requests_total{status="200"}')][0]
        md += ["Service metrics after the run: `" + count_200 + "`", ""]
    finally:
        srv.terminate()
        srv.wait(10)

    v2 = train(uri, n=40000, seed=2, max_iter=300, max_depth=None)
    d2 = promote_if_better(uri, holdout)
    md += ["## 4. Retrain and decide", "",
           f"- challenger v{d2['challenger_version']}: AUC {d2['challenger']['roc_auc']:.4f}, Brier {d2['challenger']['brier']:.4f}",
           f"- champion v{d2['old_champion_version']}: AUC {d2['champion']['roc_auc']:.4f}, Brier {d2['champion']['brier']:.4f}",
           f"- AUC gain {d2['auc_gain']:+.4f}, Brier change {d2['brier_change']:+.4f} -> **{'promoted' if d2['promoted'] else 'not promoted'}** ({d2['reason']})", ""]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "DEMO.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
