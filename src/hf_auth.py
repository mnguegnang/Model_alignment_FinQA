"""
Find the Hugging Face token without it ever being typed on a command line.

Order (first match wins):
1. `HF_TOKEN` already in the environment (Runpod secret on the pod).
2. The token file written by `hf auth login` (hidden prompt, mode 600, outside
   the repo). huggingface_hub reads it by itself (`get_token`: env, then file),
   so nothing needs exporting.
3. `HF_TOKEN` in the repo's `.env`, parsed with python-dotenv (read as
   NAME=value pairs, never executed as shell code). Refused unless the file is
   readable by its owner only (mode 600), the same rule huggingface_hub's CLI
   applies to env files.

Command line use (scripts/run_pipeline.sh):
    tok="$(python -m src.hf_auth)"   # prints the token only in case 3
The token goes through a pipe, so it is not shown, not saved in shell history,
and not visible in any process's argv. Messages go to stderr and never contain
the token.
"""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TokenError(RuntimeError):
    pass


def _default_get_token() -> str | None:
    from huggingface_hub import get_token

    return get_token()


def resolve_token(
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
    get_token: Callable[[], str | None] = _default_get_token,
) -> tuple[str, str | None]:
    """Return (source, token_to_export). token_to_export is None when the
    token is already reachable by huggingface_hub (env or login file)."""
    env = os.environ if env is None else env
    dotenv_path = PROJECT_ROOT / ".env" if dotenv_path is None else dotenv_path
    if env.get("HF_TOKEN"):
        return "environment", None
    if get_token():
        return "hf auth login", None
    if dotenv_path.exists():
        mode = stat.S_IMODE(dotenv_path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise TokenError(f"{dotenv_path.name} is readable by other users (mode {mode:o}). Run: chmod 600 {dotenv_path.name}")
        from dotenv import dotenv_values

        token = dotenv_values(dotenv_path).get("HF_TOKEN")
        if token:
            return ".env", token
    raise TokenError(
        "No Hugging Face token found. Use one of: a Runpod secret named HF_TOKEN (pod), "
        "`hf auth login` (laptop), or HF_TOKEN in .env with chmod 600."
    )


def main() -> int:
    try:
        source, token = resolve_token()
    except TokenError as exc:
        print(f"[hf_auth] {exc}", file=sys.stderr)
        return 1
    print(f"[hf_auth] token source: {source}", file=sys.stderr)
    if token:
        sys.stdout.write(token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
