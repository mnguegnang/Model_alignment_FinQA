"""
Shared generation helpers: stop tokens, decoding kwargs, truncation, and
self-consistency voting.

Root-cause context: the custom Llama-3 chat template terminates assistant turns
with <|eot_id|> (128009), but the base tokenizer's eos_token is <|end_of_text|>
(128001). Every call site passes `eos_token_id=get_stop_token_ids(tokenizer)`
and, through `generation_kwargs`, `stop_strings` so generation halts at
'</answer>' instead of being trimmed afterwards (P1-3).

No repetition penalty is ever applied (P1-2): for decoder-only models the HF
RepetitionPenaltyLogitsProcessor penalises prompt tokens by default, which are
exactly the numbers the program must copy. Neither SFT nor DPO trains with it.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

REFUSAL_PHRASE = "I cannot answer this based on the provided text."

# Llama-3 end-of-turn token string, not a credential.
EOT_TOKEN = "<|eot_id|>"  # nosec B105
LLAMA3_EOS_IDS = [128001, 128009]  # <|end_of_text|>, <|eot_id|>
STOP_STRINGS = ["</answer>"]

_RUNAWAY_MARKER = re.compile(r"assistant\s*\n")
_ANSWER_CLOSE = "</answer>"
_THOUGHT_CLOSE = "</thought>"


def get_stop_token_ids(tokenizer) -> list[int]:
    """eos plus <|eot_id|>; tokenizers without <|eot_id|> (Zephyr, Prometheus)
    simply skip it."""
    stop_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    if eot_id is not None and eot_id != tokenizer.unk_token_id and eot_id not in stop_ids:
        stop_ids.append(eot_id)
    return stop_ids


def generation_kwargs(
    tokenizer,
    max_new_tokens: int,
    temperature: float = 0.0,
    use_stop_strings: bool = True,
) -> dict[str, Any]:
    """kwargs for `model.generate`. Greedy when temperature == 0.

    `stop_strings` requires `tokenizer=` in generate (transformers >= 4.41,
    StopStringCriteria); both are passed together here.
    """
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "eos_token_id": get_stop_token_ids(tokenizer),
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        "use_cache": True,
    }
    if temperature > 0:
        kwargs["temperature"] = temperature
    if use_stop_strings:
        kwargs["stop_strings"] = list(STOP_STRINGS)
        kwargs["tokenizer"] = tokenizer
    return kwargs


def fix_generation_config(model_dir: str) -> None:
    """P1-3: make a saved Llama-3 directory stop on <|eot_id|> and decode
    greedily by default (vLLM applies generation_config.json unless the client
    overrides it)."""
    import json
    from pathlib import Path

    from transformers import GenerationConfig

    # Local directories only: read the file directly so a Hub id can never be
    # resolved and downloaded unpinned here (bandit B615).
    root = Path(model_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"fix_generation_config expects a local model directory, got {model_dir!r}")
    cfg_file = root / "generation_config.json"
    cfg = GenerationConfig.from_dict(json.loads(cfg_file.read_text())) if cfg_file.exists() else GenerationConfig()
    cfg.eos_token_id = list(LLAMA3_EOS_IDS)
    cfg.do_sample = False
    cfg.temperature = None
    cfg.top_p = None
    cfg.save_pretrained(model_dir)


def truncate_response(text: str) -> str:
    """Cut a decoded response at its natural end. Earliest match wins:
    1. end of the first </answer>
    2. end of the first refusal phrase
    3. end of </thought> when no <answer> follows (v2 answerable format)
    4. start of a runaway 'assistant\\n' turn
    """
    if not isinstance(text, str):
        return text
    cut_points: list[int] = []

    idx = text.find(_ANSWER_CLOSE)
    if idx != -1:
        cut_points.append(idx + len(_ANSWER_CLOSE))

    idx = text.find(REFUSAL_PHRASE)
    if idx != -1:
        end = idx + len(REFUSAL_PHRASE)
        rest = text[end:]
        # v2 refusals close their <answer> block; keep the closing tag.
        if rest.lstrip().startswith(_ANSWER_CLOSE):
            end += len(rest) - len(rest.lstrip()) + len(_ANSWER_CLOSE)
        cut_points.append(end)

    idx = text.find(_THOUGHT_CLOSE)
    if idx != -1:
        rest = text[idx + len(_THOUGHT_CLOSE) :].lstrip()
        if not rest.startswith("<answer>"):
            cut_points.append(idx + len(_THOUGHT_CLOSE))

    m = _RUNAWAY_MARKER.search(text)
    if m:
        cut_points.append(m.start())

    if not cut_points:
        return text.strip()
    return text[: min(cut_points)].strip()


def is_runaway(raw: str) -> bool:
    """True when anything but whitespace was cut by truncate_response."""
    return len(truncate_response(raw)) < len(str(raw).strip())


# ── Self-consistency (P1-5) ───────────────────────────────────────────────────


def vote(
    answers: list[str | None],
    same: Callable[[str, str], bool],
) -> tuple[str | None, float]:
    """Group executed answers with `same` (e.g. answers_match) and return
    (majority answer, vote share over ALL k samples). Non-executable samples
    (None) count in the denominator but never win. Ties break by first seen."""
    k = len(answers)
    if k == 0:
        return None, 0.0
    groups: list[tuple[str, int]] = []
    for ans in answers:
        if ans is None:
            continue
        for gi, (rep, count) in enumerate(groups):
            if same(rep, ans):
                groups[gi] = (rep, count + 1)
                break
        else:
            groups.append((ans, 1))
    if not groups:
        return None, 0.0
    best = max(groups, key=lambda g: g[1])
    return best[0], best[1] / k
