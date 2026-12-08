"""Automatic Hub revision pinning (src.model_utils.resolve_revision).

The Hub is faked: no network and no token are used."""

import json
from types import SimpleNamespace

import huggingface_hub
import pytest


@pytest.fixture
def fake_hub(monkeypatch):
    calls = []
    sha = {"value": "a" * 40}

    class FakeApi:
        def model_info(self, repo_id, **kw):
            calls.append(repo_id)
            return SimpleNamespace(sha=sha["value"])

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    return calls, sha


def test_first_use_fetches_and_pins(state_dir, fake_hub):
    from src.model_utils import resolve_revision

    calls, _ = fake_hub
    assert resolve_revision("org/model") == "a" * 40
    assert calls == ["org/model"]
    assert json.loads((state_dir / "revisions.json").read_text()) == {"org/model": "a" * 40}


def test_restart_reuses_pin_even_if_hub_moved(state_dir, fake_hub):
    from src.model_utils import resolve_revision

    calls, sha = fake_hub
    resolve_revision("org/model")
    sha["value"] = "b" * 40  # the repo got a new commit between stages
    assert resolve_revision("org/model") == "a" * 40
    assert calls == ["org/model"]


def test_config_revision_wins_and_is_recorded(state_dir, fake_hub):
    from src.model_utils import resolve_revision

    calls, _ = fake_hub
    assert resolve_revision("org/model", "c" * 40) == "c" * 40
    assert calls == []
    assert json.loads((state_dir / "revisions.json").read_text())["org/model"] == "c" * 40


def test_local_directory_is_not_pinned(state_dir, fake_hub, tmp_path):
    from src.model_utils import local_snapshot, resolve_revision

    calls, _ = fake_hub
    assert resolve_revision(str(tmp_path)) is None
    assert local_snapshot(str(tmp_path)) == str(tmp_path)
    assert calls == [] and not (state_dir / "revisions.json").exists()


def test_missing_sha_fails_loudly(state_dir, fake_hub):
    from src.model_utils import resolve_revision

    _, sha = fake_hub
    sha["value"] = None
    with pytest.raises(RuntimeError):
        resolve_revision("org/model")
