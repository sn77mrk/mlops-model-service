import mlflow
from mlflow.tracking import MlflowClient
from credit_mlops.data import make_loans, FEATURES
from credit_mlops.train import MODEL_NAME


def test_default_rate_is_realistic_and_reproducible():
    a, b = make_loans(5000, seed=1), make_loans(5000, seed=1)
    assert a.equals(b)
    assert 0.05 < a["default"].mean() < 0.30


def test_drift_parameter_moves_the_population():
    base, drifted = make_loans(5000, seed=2), make_loans(5000, seed=2, drift=1.0)
    assert drifted["income"].median() < base["income"].median() * 0.8
    assert drifted["num_delinquencies"].mean() > base["num_delinquencies"].mean() * 2
    assert (drifted["employment_type"] == "unemployed").mean() > (base["employment_type"] == "unemployed").mean()


def test_training_logs_metrics_registers_and_tags_challenger(trained, tracking_uri):
    assert trained["metrics"]["roc_auc"] > 0.7
    mlflow.set_tracking_uri(tracking_uri)
    c = MlflowClient()
    mv = c.get_model_version_by_alias(MODEL_NAME, "challenger")
    assert int(mv.version) == trained["version"] == 1
    run = c.get_run(trained["run_id"])
    assert "valid_roc_auc" in run.data.metrics and run.data.params["n_rows"] == "6000"
    profile = mlflow.artifacts.load_dict(f"runs:/{trained['run_id']}/reference_profile.json")
    assert set(profile["numeric"]) >= {"income", "dti"} and profile["n"] > 0
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@challenger")
    assert model.predict_proba(make_loans(10, seed=3)[FEATURES]).shape == (10, 2)
