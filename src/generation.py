"""
Shared generation helpers — stop-token handling and output truncation.

Root-cause context: the custom Llama-3 chat template terminates assistant turns
with <|eot_id|> (token 128009), but the Llama-3 *base* tokenizer's eos_token is
<|end_of_text|> (token 128001). model.generate() only stops at eos_token_id, so
without an explicit stop list the model runs past the end of its answer and
hallucinates additional "assistant" turns until max_new_tokens is exhausted.
Every inference call site must pass `eos_token_id=get_stop_token_ids(tokenizer)`.
"""

import re

# Verbatim refusal contract used across SFT targets, DPO preference data,
# and evaluation. Keep exactly in sync with the RLAIF refusal-pair generator.
REFUSAL_PHRASE = "I cannot answer this based on the provided text."

EOT_TOKEN = "<|eot_id|>"

# Decoded residue of a runaway turn header: after skip_special_tokens=True,
# '<|start_header_id|>assistant<|end_header_id|>' decodes to bare 'assistant'.
_RUNAWAY_MARKER = re.compile(r"assistant\s*\n")

_ANSWER_CLOSE = "</answer>"


def get_stop_token_ids(tokenizer) -> list[int]:
    """
    Stop tokens for Llama-3 generation: the tokenizer's eos plus <|eot_id|>
    (the turn terminator emitted by the chat template). Works for tokenizers
    that lack <|eot_id|> (e.g. Zephyr, Prometheus): the missing token is skipped.
    """
    stop_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids(EOT_TOKEN)
    if eot_id is not None and eot_id != tokenizer.unk_token_id and eot_id not in stop_ids:
        stop_ids.append(eot_id)
    return stop_ids


def truncate_response(text: str) -> str:
    """
    Defensive post-processing: cut a decoded response at its natural end.
    Priority (earliest match wins):
      1. end of the first </answer> tag        — normal completed answer
      2. end of the first refusal phrase       — unanswerable-question contract
      3. start of a runaway 'assistant\\n' turn — degenerate continuation
    Returns the stripped original text when no marker is found.
    """
    if not isinstance(text, str):
        return text

    cut_points: list[int] = []

    idx = text.find(_ANSWER_CLOSE)
    if idx != -1:
        cut_points.append(idx + len(_ANSWER_CLOSE))

    idx = text.find(REFUSAL_PHRASE)
    if idx != -1:
        cut_points.append(idx + len(REFUSAL_PHRASE))

    m = _RUNAWAY_MARKER.search(text)
    if m:
        cut_points.append(m.start())

    if not cut_points:
        return text.strip()
    return text[: min(cut_points)].strip()
