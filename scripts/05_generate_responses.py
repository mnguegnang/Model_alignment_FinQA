"""
Stage 5 — inference for every model on a frozen evaluation set.

  python scripts/05_generate_responses.py --split test            # all models
  python scripts/05_generate_responses.py --split dev --models sft dpo
  python scripts/05_generate_responses.py --split dev --models sft --gold-evidence   # H8 ablation

Items come from data/processed/<split>_items.jsonl (00_prepare_data.py): the
full answerable split plus the 3-type unanswerable set, identical for all
models. One results file per model: results/responses/<split>/<model>.jsonl,
one fsync'ed line per item, so a restart generates only the missing items.

Per item it records the raw text, the stop reason (eot / eos / stop_string /
length — P2-4 acceptance is eot after </answer> or </thought>), the grammar
check (P1-4), optional self-consistency samples (P1-5), optional two-step
evidence selection (P3-1), and the precision the model ran in (P2-5).
Scoring is done separately and deterministically by 07_exact_match_eval.py.

Self-consistency samples (P1-5/H1) go to a sidecar results/responses/<split>/
<model>.sc.jsonl, only for the models in self_consistency.models (all when
null). Existing greedy responses are kept: switching sampling on later
generates the k samples only, never the greedy answer again.

--gold-evidence (H8, diagnostic): answerable items only, with the context cut
to the gold rows/sentences (plus the table header), written to
results/responses/<split>_gold_evidence/. No self-consistency samples.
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
    gold_evidence_ids,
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


def run_item(gen, item: dict, mcfg: dict, cfg: dict, gold_evidence: bool = False) -> dict:
    rec = item["record"]
    version = mcfg.get("prompt_version", "v2")
    use_grammar = bool(cfg.get("constrained")) and version == "v2"
    backend = cfg.get("backend", "hf")
    t0 = time.time()
    evidence_step = None
    if gold_evidence:
        if version != "v2":
            raise ValueError("--gold-evidence needs the indexed v2 prompt")
        prompt = format_program_step_prompt(rec, gold_evidence_ids(rec))
    elif cfg.get("two_step_evidence") and version == "v2":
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
    out["latency_s"] = round(time.time() - t0, 3)
    return out


def sc_models(cfg: dict) -> set[str] | None:
    """Models that get self-consistency samples; None = all; empty = sampling off."""
    sc = cfg.get("self_consistency") or {}
    if not sc.get("enabled"):
        return set()
    return None if sc.get("models") is None else set(sc["models"])


def sample_item(gen, item: dict, prompt: str, mcfg: dict, cfg: dict) -> dict:
    """k sampled responses for the prompt the greedy answer used (P1-5)."""
    sc = cfg["self_consistency"]
    use_grammar = bool(cfg.get("constrained")) and mcfg.get("prompt_version", "v2") == "v2"
    regex = build_response_regex(item["record"], prompt) if (use_grammar and cfg.get("backend", "hf") == "vllm") else None
    samples = gen.generate(prompt, n=sc["k"], temperature=sc["temperature"], max_new_tokens=cfg["max_new_tokens"], regex=regex)
    return {"uid": item["uid"], "sc_samples": [x.text for x in samples], "k": sc["k"], "temperature": sc["temperature"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None, help="smoke runs only")
    parser.add_argument("--gold-evidence", action="store_true", help="H8: answerable items, gold evidence only")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    items = read_jsonl(EVAL_SETS_DIR / f"{args.split}_items.jsonl")
    out_split = args.split
    if args.gold_evidence:
        items = [it for it in items if it["question_type"] == "answerable"]
        out_split = f"{args.split}_gold_evidence"
    if args.limit:
        items = items[: args.limit]
    sampled = set() if args.gold_evidence else sc_models(cfg)

    for key, mcfg in cfg["models"].items():
        if args.models and key not in args.models:
            continue
        with_sc = sampled is None or key in sampled
        stage = f"generate_{out_split}_{key}"
        state = StageState(stage)
        rdir = Path(cfg["results_dir"]) / "responses" / out_split
        store = JsonlStore(rdir / f"{key}.jsonl", key_field="uid")
        sc_store = JsonlStore(rdir / f"{key}.sc.jsonl", key_field="uid") if with_sc else None
        todo = [it for it in items if it["uid"] not in store]
        sc_todo = [it for it in items if it["uid"] not in sc_store] if sc_store is not None else []
        if not todo and not sc_todo:
            print(f"[{key}] {len(store)}/{len(items)} done — skipping")
            state.mark_done(n=len(store), sc=len(sc_store) if sc_store is not None else 0)
            continue
        print(f"[{key}] {len(todo)} of {len(items)} items to generate; {len(sc_todo)} need self-consistency samples")
        params = {
            "model": mcfg,
            "split": out_split,
            "backend": cfg.get("backend", "hf"),
            "constrained": cfg.get("constrained"),
            "self_consistency": cfg.get("self_consistency") if with_sc else None,
            "two_step_evidence": cfg.get("two_step_evidence"),
            "max_new_tokens": cfg["max_new_tokens"],
            "temperature": cfg["temperature"],
        }
        with tracking.stage_run(stage, params=params, tags={"model_key": key, "split": out_split}, state=state):
            gen, model = build_generator(mcfg, cfg.get("backend", "hf"))
            reasons: collections.Counter = collections.Counter()
            t_start = time.time()
            for n, item in enumerate(todo, 1):
                row = run_item(gen, item, mcfg, cfg, gold_evidence=args.gold_evidence)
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
            if sc_todo:
                prompts = {r["uid"]: r["user_prompt"] for r in store.records()}
                for n, item in enumerate(sc_todo, 1):
                    sc_store.append(sample_item(gen, item, prompts[item["uid"]], mcfg, cfg))
                    if n % 50 == 0 or n == len(sc_todo):
                        tracking.log_metrics({"sc_items_done": len(sc_store)}, step=len(sc_store))
                        print(f"  [{key}] self-consistency {len(sc_store)}/{len(items)}")
                tracking.log_artifact(sc_store.path, f"responses/{out_split}")
            if model is not None:
                from src.model_utils import free

                free(model)
            tracking.log_artifact(store.path, f"responses/{out_split}")
        state.mark_done(n=len(store), sc=len(sc_store) if sc_store is not None else 0)


if __name__ == "__main__":
    main()
