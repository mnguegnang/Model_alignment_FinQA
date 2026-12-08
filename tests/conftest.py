import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE", "1")  # unit tests never write to the project store


@pytest.fixture(scope="session")
def test_split():
    from src.finqa_data import load_split

    return load_split("test")


@pytest.fixture(scope="session")
def train_split():
    from src.finqa_data import load_split

    return load_split("train")


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    import src.resume as r

    monkeypatch.setattr(r, "STATE_DIR", tmp_path / "state")
    return tmp_path / "state"
