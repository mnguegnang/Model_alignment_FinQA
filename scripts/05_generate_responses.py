"""
Stage 5 — inference for every model on a frozen evaluation set.

  python scripts/05_generate_responses.py --split test            # all models
  python scripts/05_generate_responses.py --split dev --models sft dpo

Items come from data/processed/<split>_items.jsonl (00_prepare_data.py): the
full answerable split plus the 3-type unanswerable set, identical for all
models. One results file per model: results/responses/<split>/<model>.jsonl,
one fsync'ed line per item, so a restart generates only the missing items.

Per item it records the raw text, the stop reason (eot / eos / stop_string /
length — P2-4 acceptance is eot after </answer> or </thought>), the grammar
check (P1-4), optional self-consistency samples (P1-5), optional two-step
evidence selection (P3-1), and the precision the model ran in (P2-5).
Scoring is done separately and deterministically by 07_exact_match_eval.py.
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.constrained import build_response_regex, matches_grammar  # noqa: E402
from src.data_formatting import (  # noqa: E402
    format_evidence_step_prompt,
    format_finqa_to_prompt,
    format_program_step_prompt,
    visible_evidence_ids,
)
from src.resume import JsonlStore, StageState  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402


def build_generator(mcfg: dict, backend: str):
    if backend == "vllm":
        if mcfg.get("adapter_path"):
            raise ValueError(f"{mcfg['name']}: the vLLM backend needs a merged model (adapter_path must be null)")
        from src.inference import VLLMGenerator

        return VLLMGenerator(mcfg["model_id"]), None
    from src.inference import HFGenerator
    from src.model_utils import load_causal_lm, load_tokenizer

    tok = load_tokenizer(mcfg["model_id"])
    model = load_causal_lm(mcfg["model_id"], mcfg.get("adapter_path"), precision=mcfg.get("precision", "bf16"))
    return HFGenerator(model, tok), model


def run_item(gen, item: dict, mcfg: dict, cfg: dict) -> dict:
    rec = item["record"]
    version = mcfg.get("prompt_version", "v2")
    use_grammar = bool(cfg.get("constrained")) and version == "v2"
    backend = cfg.get("backend", "hf")
    t0 = time.time()
    evidence_step = None
    if cfg.get("two_step_evidence") and version == "v2":
        from src.inference import parse_evidence_line

        step1 = gen.generate(format_evidence_step_prompt(rec), max_new_tokens=64)[0]
        ids = parse_evidence_line(step1.text, visible_evidence_ids(rec))
        evidence_step = ",".join(ids)
        prompt = format_program_step_prompt(rec, ids) if ids else format_finqa_to_prompt(rec, version)
    else:
        prompt = format_finqa_to_prompt(rec, version)
    regex = build_response_regex(rec, prompt) if use_grammar else None
    vllm_regex = regex if (use_grammar and backend == "vllm") else None

    main = gen.generate(prompt, n=1, temperature=cfg["temperature"], max_new_tokens=cfg["max_new_tokens"], regex=vllm_regex)[0]
    out = {
        "uid": item["uid"],
        "user_prompt": prompt,
        "response": main.text,
        "stop_reason": main.stop_reason,
        "n_new_tokens": main.n_new_tokens,
        "grammar_ok": matches_grammar(main.text.split("<|eot_id|>")[0], regex) if regex else None,
        "evidence_step": evidence_step,
    }
    sc = cfg.get("self_consistency") or {}
    if sc.get("enabled"):
        samples = gen.generate(
            prompt, n=sc["k"], temperature=sc["temperature"], max_new_tokens=cfg["max_new_tokens"], regex=vllm_regex
        )
        out["sc_samples"] = [s.text for s in samples]
    out["latency_s"] = round(time.time() - t0, 3)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke runs only")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    items = read_jsonl(EVAL_SETS_DIR / f"{args.split}_items.jsonl")
    if args.limit:
        items = items[: args.limit]

    for key, mcfg in cfg["models"].items():
        if args.models and key not in args.models:
            continue
        stage = f"generate_{args.split}_{key}"
        state = StageState(stage)
        store = JsonlStore(Path(cfg["results_dir"]) / "responses" / args.split / f"{key}.jsonl", key_field="uid")
        todo = [it for it in items if it["uid"] not in store]
        if not todo:
            print(f"[{key}] {len(store)}/{len(items)} done — skipping")
            state.mark_done(n=len(store))
            continue
        print(f"[{key}] {len(todo)} of {len(items)} items to generate")
        params = {
            "model": mcfg,
            "split": args.split,
            "backend": cfg.get("backend", "hf"),
            "constrained": cfg.get("constrained"),
            "self_consistency": cfg.get("self_consistency"),
            "two_step_evidence": cfg.get("two_step_evidence"),
            "max_new_tokens": cfg["max_new_tokens"],
            "temperature": cfg["temperature"],
        }
        with tracking.stage_run(stage, params=params, tags={"model_key": key, "split": args.split}, state=state):
            gen, model = build_generator(mcfg, cfg.get("backend", "hf"))
            reasons: collections.Counter = collections.Counter()
            t_start = time.time()
            for n, item in enumerate(todo, 1):
                row = run_item(gen, item, mcfg, cfg)
                row.update(
                    {
                        "model_key": key,
                        "model_name": mcfg["name"],
                        "precision": mcfg.get("precision", "bf16"),
                        "prompt_version": mcfg.get("prompt_version", "v2"),
                    }
                )
                store.append(row)
                reasons[row["stop_reason"]] += 1
                if n % 50 == 0 or n == len(todo):
                    total = sum(reasons.values())
                    tracking.log_metrics(
                        {
                            "items_done": len(store),
                            "items_per_min": n / max(1e-9, (time.time() - t_start) / 60),
                            **{f"stop_{k}": v / total for k, v in reasons.items()},
                        },
                        step=len(store),
                    )
                    print(f"  [{key}] {len(store)}/{len(items)}")
            if model is not None:
                from src.model_utils import free

                free(model)
            tracking.log_artifact(store.path, f"responses/{args.split}")
        state.mark_done(n=len(store))


if __name__ == "__main__":
    main()
