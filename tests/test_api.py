import json
import pytest
from fastapi.testclient import TestClient
from credit_mlops.data import make_loans, FEATURES
from credit_mlops.registry import export_champion, promote_if_better
from credit_mlops.serve.app import create_app

GOOD = {"age": 35, "income": 5200.0, "loan_amount": 12000.0, "term_months": 36, "dti": 0.25,
        "credit_history_years": 8.0, "num_delinquencies": 0, "employment_type": "employed"}


@pytest.fixture(scope="module")
def release(trained, tracking_uri, holdout, tmp_path_factory):
    promote_if_better(tracking_uri, holdout)
    d = tmp_path_factory.mktemp("release")
    export_champion(tracking_uri, d)
    return d


@pytest.fixture()
def client(release, tmp_path):
    log = tmp_path / "pred.jsonl"
    c = TestClient(create_app(model_path=str(release / "model"), log_path=str(log)))
    c.log = log
    return c


def test_predict_returns_probability_decision_and_version(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1 and body["decision"] in ("approve", "review")
    assert body["model_version"] == "1"


def test_riskier_applicant_scores_higher(client):
    risky = {**GOOD, "dti": 0.7, "num_delinquencies": 4, "employment_type": "unemployed", "loan_amount": 40000.0}
    assert client.post("/predict", json=risky).json()["default_probability"] > client.post("/predict", json=GOOD).json()["default_probability"]


@pytest.mark.parametrize("patch", [{"age": 5}, {"income": -1}, {"employment_type": "astronaut"}, {"dti": 3},
                                   {"term_months": "abc"}, {"num_delinquencies": 1.5}])
def test_invalid_input_is_rejected_with_422(client, patch):
    assert client.post("/predict", json={**GOOD, **patch}).status_code == 422


def test_missing_field_is_rejected(client):
    bad = dict(GOOD); bad.pop("income")
    assert client.post("/predict", json=bad).status_code == 422


def test_requests_are_logged_for_monitoring(client):
    client.post("/predict", json=GOOD)
    client.post("/predict", json={**GOOD, "age": 50})
    rows = [json.loads(l) for l in client.log.read_text().splitlines()]
    assert len(rows) == 2 and rows[1]["features"]["age"] == 50 and "score" in rows[0] and rows[0]["model_version"] == "1"


def test_prometheus_metrics_count_requests_and_errors(client):
    client.post("/predict", json=GOOD)
    client.post("/predict", json={**GOOD, "age": 5})
    text = client.get("/metrics").text
    assert 'scoring_requests_total{status="200"} 1.0' in text and 'scoring_requests_total{status="422"} 1.0' in text
    assert "scoring_latency_seconds_bucket" in text and "scoring_default_probability_count 1.0" in text


def test_health_is_alive_and_ready_reports_model(client):
    assert client.get("/health").json() == {"status": "alive"}
    assert client.get("/ready").json()["model_version"] == "1"


def test_service_without_model_is_alive_but_not_ready():
    c = TestClient(create_app(model_path="/does/not/exist"))
    assert c.get("/health").status_code == 200
    assert c.get("/ready").status_code == 503
    assert c.post("/predict", json=GOOD).status_code == 503
