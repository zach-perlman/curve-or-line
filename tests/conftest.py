import pytest


@pytest.fixture(autouse=True)
def _no_wandb(monkeypatch):
    """Tests never log to W&B: the box's .env (exported by the Makefile) and the VPS shell carry WANDB_API_KEY, and
    curveline.run mirrors every non-smoke run when it is set. Child processes inherit the deletion."""
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
