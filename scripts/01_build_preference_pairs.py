"""
Stage 1 (after SFT) — rule-labelled DPO preference pairs (IMPROVEMENT_PLAN P2-3).

Replaces the Zephyr-annotated RLAIF generator (kept in scripts/legacy/). For
FinQA train questions the gold answer, program and evidence are known, so each
of k candidates (one temperature) is scored by the executor and the grounding
checks, then paired by outcome with a recorded `pair_type`. Unanswerable train
prompts (three types, P0-4) give refuse_vs_fabricate pairs whose chosen side
is the formatted refusal (P2-2). Prompts the rules cannot order give no pair.

Resumable: candidates.jsonl gains one fsync'ed line per prompt; a restart
samples only the missing prompts. Pairing is a pure function of that file.
MLflow run "preferences": progress, label distribution, pair counts per type.
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.data_formatting import (  # noqa: E402
    build_unanswerable_set,
    format_finqa_to_prompt,
    format_finqa_to_target,
    refusal_target,
    visible_evidence_ids,
)
from src.finqa_data import load_split  # noqa: E402
from src.metrics import score_response  # noqa: E402
from src.preferences import PAIR_TYPES, build_pairs, classify_candidate, stratified_holdout  # noqa: E402
from src.resume import JsonlStore, StageState  # noqa: E402
from src.runtime import chdir_root, load_config, make_item, set_seed, write_jsonl  # noqa: E402


def sample_items(cfg: dict) -> list[dict]:
    train = load_split("train")
    rng = random.Random(cfg["seed"])
    answerable = rng.sample(train, min(cfg["num_prompts"], len(train)))
    unans = build_unanswerable_set(train, cfg["num_unanswerable"], seed=cfg["seed"] + 7)
    return [make_item(r, "train", "answerable") for r in answerable] + [make_item(r, "train", "unanswerable") for r in unans]


def label_candidates(item: dict, texts: list[str], prompt: str) -> list[str]:
    rec = item["record"]
    visible = set(visible_evidence_ids(rec))
    labels = []
    for t in texts:
        s = score_response(
            t, prompt, item["question_type"], item["ground_truth"], item["gold_program"], item["gold_evidence"], rec["table"]
        )
        labels.append(classify_candidate(s, visible))
    return labels


def make_pairs(store: JsonlStore, items_by_uid: dict, cfg: dict) -> tuple[list[dict], dict]:
    rng = random.Random(cfg["seed"])
    version = cfg["prompt_version"]
    pairs: list[dict] = []
    unordered = 0
    for rec in sorted(store.records(), key=lambda r: r["uid"]):
        item = items_by_uid.get(rec["uid"])
        if item is None:
            continue
        gold = format_finqa_to_target(item["record"], version) if item["question_type"] == "answerable" else None
        cands = [(c["text"], c["label"]) for c in rec["candidates"]]
        got = build_pairs(
            rec["prompt"], item["question_type"], cands, gold, refusal_target(version), rng, cfg["false_refusal_pair_prob"]
        )
        unordered += not got
        pairs.extend(got)
    stats = {"pairs_total": len(pairs), "prompts_unordered": unordered}
    stats.update({f"pairs_{t}": sum(p["pair_type"] == t for p in pairs) for t in PAIR_TYPES})
    return pairs, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/preference_config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="smoke runs only")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    state = StageState("preferences")
    out_dir = Path(cfg["out_dir"])
    if state.done and (out_dir / "pairs_train.jsonl").exists():
        print("Preference pairs already built.")
        return

    items = sample_items(cfg)
    if args.limit:
        items = items[: args.limit]
    by_uid = {it["uid"]: it for it in items}
    store = JsonlStore(cfg["candidates_path"], key_field="uid")
    todo = [it for it in items if it["uid"] not in store]
    print(f"{len(items)} prompts, {len(store)} done, {len(todo)} to sample (torn lines dropped: {store.dropped_lines})")

    with tracking.stage_run("preferences", params=cfg, state=state):
        if todo:
            from src.inference import HFGenerator
            from src.model_utils import free, load_causal_lm, load_tokenizer

            tok = load_tokenizer(cfg["sft_merged_path"])
            model = load_causal_lm(cfg["sft_merged_path"], precision=cfg["precision"])
            gen = HFGenerator(model, tok)
            label_counts: collections.Counter = collections.Counter()
            for n, item in enumerate(todo, 1):
                prompt = format_finqa_to_prompt(item["record"], cfg["prompt_version"])
                outs = gen.generate(prompt, n=cfg["k"], temperature=cfg["temperature"], max_new_tokens=cfg["max_new_tokens"])
                texts = [o.text for o in outs]
                labels = label_candidates(item, texts, prompt)
                label_counts.update(labels)
                store.append(
                    {
                        "uid": item["uid"],
                        "question_type": item["question_type"],
                        "prompt": prompt,
                        "temperature": cfg["temperature"],
                        "candidates": [
                            {"text": t, "label": lab, "stop_reason": o.stop_reason} for t, lab, o in zip(texts, labels, outs)
                        ],
                    }
                )
                if n % 25 == 0 or n == len(todo):
                    total = sum(label_counts.values())
                    tracking.log_metrics(
                        {"prompts_done": len(store), **{f"label_share_{k}": v / total for k, v in label_counts.items()}},
                        step=len(store),
                    )
                    print(f"  {len(store)}/{len(items)} prompts sampled")
            free(model)

        pairs, stats = make_pairs(store, by_uid, cfg)
        train, evals = stratified_holdout(pairs, cfg["eval_fraction"], cfg["seed"])
        write_jsonl(out_dir / "pairs_train.jsonl", train)
        write_jsonl(out_dir / "pairs_eval.jsonl", evals)
        stats.update({"pairs_train": len(train), "pairs_eval": len(evals)})
        print(stats)
        tracking.log_metrics(stats)
        tracking.log_dict(stats, "preference_stats.json")
    state.mark_done(**stats)


if __name__ == "__main__":
    main()
