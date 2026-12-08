"""Token lookup order and the .env permission check (src.hf_auth). Fake tokens only."""

import os

import pytest

from src.hf_auth import TokenError, resolve_token

FAKE = "hf_" + "x" * 34


def _dotenv(tmp_path, mode, body=f"HF_TOKEN={FAKE}\n"):
    p = tmp_path / ".env"
    p.write_text(body)
    os.chmod(p, mode)
    return p


def test_environment_wins(tmp_path):
    p = _dotenv(tmp_path, 0o600)
    assert resolve_token({"HF_TOKEN": FAKE}, p, lambda: None) == ("environment", None)


def test_login_file_needs_no_export(tmp_path):
    p = _dotenv(tmp_path, 0o600)
    assert resolve_token({}, p, lambda: FAKE) == ("hf auth login", None)


def test_dotenv_with_mode_600_is_exported(tmp_path):
    p = _dotenv(tmp_path, 0o600)
    assert resolve_token({}, p, lambda: None) == (".env", FAKE)


@pytest.mark.parametrize("mode", [0o644, 0o664, 0o640])
def test_dotenv_readable_by_others_is_refused(tmp_path, mode):
    p = _dotenv(tmp_path, mode)
    with pytest.raises(TokenError, match="chmod 600"):
        resolve_token({}, p, lambda: None)


def test_dotenv_is_parsed_not_executed(tmp_path):
    marker = tmp_path / "pwned"
    p = _dotenv(tmp_path, 0o600, f"HF_TOKEN={FAKE}\ntouch {marker}\n")
    assert resolve_token({}, p, lambda: None) == (".env", FAKE)
    assert not marker.exists()


def test_nothing_found(tmp_path):
    with pytest.raises(TokenError, match="No Hugging Face token"):
        resolve_token({}, tmp_path / ".env", lambda: None)


def test_error_messages_never_contain_the_token(tmp_path):
    p = _dotenv(tmp_path, 0o644)
    with pytest.raises(TokenError) as exc:
        resolve_token({}, p, lambda: None)
    assert FAKE not in str(exc.value)
