import mlflow
import pytest
from mlflow.tracking import MlflowClient
from credit_mlops.registry import export_champion, promote_if_better, rollback
from credit_mlops.train import MODEL_NAME, train


def alias(tracking_uri, name):
    mlflow.set_tracking_uri(tracking_uri)
    try:
        return int(MlflowClient().get_model_version_by_alias(MODEL_NAME, name).version)
    except Exception:
        return None


@pytest.fixture(scope="module")
def uri(tmp_path_factory):
    return f"sqlite:///{tmp_path_factory.mktemp('reg')}/mlflow.db"


def test_promotion_flow_and_rollback(uri, holdout):
    v1 = train(uri, n=6000, seed=0, max_iter=60)                      # first model -> champion automatically
    assert v1["version"] == 1
    assert promote_if_better(uri, holdout)["promoted"] and alias(uri, "champion") == 1

    train(uri, n=800, seed=1, max_iter=15, max_depth=2)               # clearly worse challenger (v2)
    worse = promote_if_better(uri, holdout)
    assert not worse["promoted"] and "AUC gain" in worse["reason"] and alias(uri, "champion") == 1

    train(uri, n=6000, seed=0, max_iter=60)                           # same recipe again (v3): no real gain, not promoted
    same = promote_if_better(uri, holdout, min_auc_gain=0.01)
    assert not same["promoted"] and alias(uri, "champion") == 1

    train(uri, n=40000, seed=2, max_iter=300, max_depth=None)         # much more data and capacity (v4)
    better = promote_if_better(uri, holdout, min_auc_gain=0.002)
    assert better["promoted"], better
    assert alias(uri, "champion") == 4 and alias(uri, "previous") == 1

    assert rollback(uri) == {"rolled_back": True, "champion_version": 1}
    assert alias(uri, "champion") == 1 and alias(uri, "previous") == 4


def test_export_champion_writes_model_profile_and_version(uri, tmp_path):
    info = export_champion(uri, tmp_path / "release")
    assert info["name"] == MODEL_NAME and info["version"] == alias(uri, "champion")
    for f in ("model", "reference_profile.json", "model_info.json"):
        assert (tmp_path / "release" / f).exists()
