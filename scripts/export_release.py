"""Train v1, promote it, export the champion into ./release (used by the Docker build).  python scripts/export_release.py"""
import sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from credit_mlops.data import make_loans
from credit_mlops.registry import export_champion, promote_if_better
from credit_mlops.train import train

work = Path(tempfile.mkdtemp(prefix="mlops-release-"))
uri = f"sqlite:///{work}/mlflow.db"
train(uri, n=20000, seed=0, max_iter=150)
print(promote_if_better(uri, make_loans(10000, seed=999))["reason"])
export_champion(uri, ROOT / "release")
print("exported to", ROOT / "release")
