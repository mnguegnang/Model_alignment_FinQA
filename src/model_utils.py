"""
Model loading shared by every GPU stage (HF transformers + PEFT).

Precision (P2-5): one precision end to end. Default "bf16" — SFT trains in
bf16, DPO trains on the bf16 SFT-merged model, the merge writes bf16, and the
evaluation loads bf16. "4bit" (NF4) remains available for 24 GB GPUs, and is
then recorded in the eval rows so a 4-bit number is never compared with a
bf16 one silently.

Special tokens (P2-4): if the Llama-3 base has (near-)zero embedding rows for
<|start_header_id|>, <|end_header_id|>, <|eot_id|>, LoRA on attention/MLP
cannot make the model emit <|eot_id|>. `fix_untrained_special_tokens` sets
those rows to the mean of the trained rows in BOTH the input and the output
embedding (Llama-3-8B does not tie them), and every later load re-applies the
same deterministic fix before the adapter is attached, so training, merge and
evaluation see identical base weights. The rows are then trained: input rows
with PEFT trainable tokens, the output side with lm_head in modules_to_save
(see `special_token_peft_kwargs` for why not trainable tokens on lm_head).

Revisions: every Hub load goes through `resolve_revision`. The first time a Hub
model is needed, its current commit SHA is fetched (`HfApi.model_info(...).sha`)
and written to state/revisions.json; every later stage and every restart
reuses that SHA. SFT, both merges, evaluation and the judge therefore load the
same weights even if the Hub repo is updated mid-pipeline. A revision set in a
config wins and is recorded the same way.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

SPECIAL_TOKEN_IDS = [128006, 128007, 128009]  # start_header, end_header, eot
FIX_MARKER = "special_tokens_fix.json"
NORM_THRESHOLD = 1e-3
REVISIONS_FILE = "revisions.json"


def resolve_revision(model_id: str, revision: str | None = None) -> str | None:
    """Commit SHA to load `model_id` at; None for a local directory.

    Order: explicit `revision` > SHA already pinned in state/revisions.json >
    current Hub SHA (fetched once, then pinned)."""
    from src import resume, tracking

    if Path(model_id).exists():
        return None
    path = resume.STATE_DIR / REVISIONS_FILE
    pins: dict[str, str] = resume.read_json_if_exists(path) or {}
    if revision:
        sha = revision
    elif model_id in pins:
        sha = pins[model_id]
    else:
        from huggingface_hub import HfApi

        fetched = HfApi().model_info(model_id).sha
        if not fetched:
            raise RuntimeError(f"the Hub returned no commit SHA for {model_id}; set its revision in the config")
        sha = fetched
        print(f"[revision] pinned {model_id} at {sha} (state/{REVISIONS_FILE})")
    if pins.get(model_id) != sha:
        if model_id in pins:
            print(f"[revision] {model_id}: config revision {sha} replaces pinned {pins[model_id]}")
        pins[model_id] = sha
        resume.atomic_write_json(path, pins)
    tracking.set_tag_safe(f"revision.{model_id.replace('/', '__')}", sha)
    return sha


def local_snapshot(model_id: str, revision: str | None = None) -> str:
    """Local path for engines that take a directory (vLLM): a Hub id is
    downloaded at its pinned SHA into the HF cache; a local path is returned as is."""
    sha = resolve_revision(model_id, revision)
    if sha is None:
        return model_id
    from huggingface_hub import snapshot_download

    return snapshot_download(model_id, revision=sha)


def special_token_peft_kwargs(ids: list[int] | None = None) -> dict:
    """PEFT kwargs that train the special-token rows on both sides (P2-4).

    Input side: PEFT trainable tokens on `embed_tokens` (only the listed rows).
    Output side: the whole `lm_head` via `modules_to_save`. Trainable tokens on
    `lm_head` cannot be used with TRL 1.19: SFTTrainer computes the loss with a
    fused LM head that reads `lm_head.weight`/`.bias` directly
    (trl/trainer/utils.py, `_fused_forward`); `TrainableTokensWrapper` has no
    `bias` and its row deltas would be bypassed. `ModulesToSaveWrapper` forwards
    `.weight` to the trainable copy, so the fused path trains it (verified on a
    tiny model, tests/test_smoke_tiny_model.py)."""
    ids = list(SPECIAL_TOKEN_IDS if ids is None else ids)
    return {"trainable_token_indices": {"embed_tokens": ids}, "modules_to_save": ["lm_head"]}


def load_tokenizer(model_id: str, revision: str | None = None):
    from transformers import AutoTokenizer

    from src.data_formatting import apply_llama3_chat_template

    revision = resolve_revision(model_id, revision)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    apply_llama3_chat_template(tok)
    return tok


def quant_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )


def special_token_norms(model) -> dict[int, dict[str, float]]:
    emb_in = model.get_input_embeddings().weight
    emb_out = model.get_output_embeddings().weight
    return {
        t: {"input_norm": float(emb_in[t].float().norm()), "output_norm": float(emb_out[t].float().norm())}
        for t in SPECIAL_TOKEN_IDS
    }


def needs_special_token_fix(norms: dict) -> bool:
    return any(v["input_norm"] < NORM_THRESHOLD or v["output_norm"] < NORM_THRESHOLD for v in norms.values())


def fix_untrained_special_tokens(model, token_ids: list[int] | None = None) -> list[int]:
    """Mean-initialise near-zero rows (input and output embedding). Returns the
    ids that were changed. Deterministic: depends only on the base weights."""
    import torch

    ids = token_ids or SPECIAL_TOKEN_IDS
    changed: list[int] = []
    with torch.no_grad():
        for emb in (model.get_input_embeddings().weight, model.get_output_embeddings().weight):
            norms = emb.float().norm(dim=1)
            trained = norms >= NORM_THRESHOLD
            mean = emb[trained].float().mean(dim=0).to(emb.dtype)
            for t in ids:
                if norms[t] < NORM_THRESHOLD:
                    emb[t] = mean
                    if t not in changed:
                        changed.append(t)
    return changed


def write_fix_marker(adapter_dir: str | Path, token_ids: list[int]) -> None:
    from src.resume import atomic_write_json

    atomic_write_json(Path(adapter_dir) / FIX_MARKER, {"token_ids": token_ids})


def read_fix_marker(adapter_dir: str | Path | None) -> list[int]:
    if not adapter_dir:
        return []
    p = Path(adapter_dir) / FIX_MARKER
    return json.loads(p.read_text())["token_ids"] if p.exists() else []


def load_causal_lm(
    model_id: str,
    adapter_path: str | None = None,
    precision: str = "bf16",
    device_map: str | dict = "auto",
    revision: str | None = None,
    for_training: bool = False,
):
    """Load base (+ optional adapter). Re-applies the special-token fix when
    the adapter directory carries the marker written at SFT time."""
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict = {"device_map": device_map}
    if precision == "4bit":
        kwargs["quantization_config"] = quant_config()
    elif precision == "bf16":
        kwargs["dtype"] = torch.bfloat16
    else:
        raise ValueError(f"unknown precision {precision!r}")
    revision = resolve_revision(model_id, revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, **kwargs)
    fixed = read_fix_marker(adapter_path)
    if fixed:  # embeddings stay unquantized under NF4, so the fix applies to both
        fix_untrained_special_tokens(model, fixed)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=for_training)
    if not for_training:
        model.eval()
    return model


def free(*objs) -> None:
    import torch

    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def chat_input_ids(tokenizer, user_prompt: str, device):
    """Token ids for one user turn + generation prompt (BatchEncoding-safe)."""
    result = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}], add_generation_prompt=True, return_tensors="pt"
    )
    ids = result["input_ids"] if hasattr(result, "keys") else result
    return ids.to(device)


def merge_adapter(base_id: str, adapter_path: str, out_dir: str, revision: str | None = None) -> str:
    """Merge a LoRA adapter into bf16 base weights and save a standalone model.

    Idempotent and crash-safe: writes to <out_dir>.tmp, then moves it into
    place and marks it complete. The saved tokenizer carries the Llama-3 chat
    template, and generation_config.json stops on <|eot_id|> with greedy
    decoding (P1-3) — vLLM applies that file by default.
    """
    from src.generation import fix_generation_config
    from src.resume import atomic_dir_commit, dir_complete, mark_dir_complete

    out = Path(out_dir)
    if dir_complete(out):
        print(f"Merged model already complete: {out}")
        return str(out)
    tmp = out.with_name(out.name + ".tmp")
    model = load_causal_lm(base_id, adapter_path, precision="bf16", device_map="auto", revision=revision)
    merged = model.merge_and_unload()
    merged.save_pretrained(str(tmp), safe_serialization=True)
    tok = load_tokenizer(base_id, revision)
    tok.save_pretrained(str(tmp))
    fix_generation_config(str(tmp))
    mark_dir_complete(tmp, base=base_id, adapter=adapter_path)
    free(merged, model)
    atomic_dir_commit(tmp, out)
    print(f"Merged → {out}")
    return str(out)
