"""Send requests to a running container and check responses.  python scripts/smoke_container.py http://localhost:8000"""
import sys, httpx
from credit_mlops.data import FEATURES, make_loans
base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
assert httpx.get(base + "/ready", timeout=5).status_code == 200
rows = make_loans(50, seed=3)[FEATURES].to_dict("records")
probs = [httpx.post(base + "/predict", json=r, timeout=5).json()["default_probability"] for r in rows]
bad = httpx.post(base + "/predict", json={"income": -1}, timeout=5)
assert bad.status_code == 422, bad.status_code
m = httpx.get(base + "/metrics", timeout=5).text
assert "scoring_requests_total" in m
print(f"OK: 50 predictions (mean p={sum(probs)/len(probs):.3f}), invalid payload -> 422, /metrics exposes counters")
