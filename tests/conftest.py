import pytest
from credit_mlops.data import make_loans
from credit_mlops.train import train


@pytest.fixture(scope="session")
def tracking_uri(tmp_path_factory):
    d = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{d}/mlflow.db"


@pytest.fixture(scope="session")
def trained(tracking_uri):
    """One small model registered as challenger (v1)."""
    return train(tracking_uri, n=6000, seed=0, max_iter=60)


@pytest.fixture(scope="session")
def holdout():
    return make_loans(6000, seed=999)
