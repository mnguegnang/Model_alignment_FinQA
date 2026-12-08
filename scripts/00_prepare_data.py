"""
Stage 0 — download the pinned FinQA splits and freeze the evaluation sets.

Outputs (data/processed/, deterministic for a given seed):
  test_items.jsonl  — all answerable test items (1,147 by default) + an
                      unanswerable set of `refusal_set_size`, three types,
                      drawn by its own seeded sample over ALL test indices (P0-2)
  dev_items.jsonl   — the same for the dev split (tuning only)

Every item carries uid, FinQA id, split_index, gold program and gold evidence
(P0-1), so scoring joins on id and never on row position.

CPU only, a few seconds. Safe to re-run: identical output for identical config.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.data_formatting import build_unanswerable_set  # noqa: E402
from src.finqa_data import FINQA_COMMIT, SIZES, load_split  # noqa: E402
from src.resume import StageState  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, make_item, write_jsonl  # noqa: E402


def build_items(split: str, n: int | None, n_unanswerable: int, seed: int) -> list[dict]:
    records = load_split(split)
    if len(records) != SIZES[split]:
        raise RuntimeError(f"{split}: {len(records)} records, expected {SIZES[split]}")
    if n is None or n >= len(records):
        answerable = list(records)
    else:
        answerable = random.Random(seed).sample(records, n)
    items = [make_item(r, split, "answerable") for r in answerable]
    unans = build_unanswerable_set(records, n_unanswerable, seed=seed + 1)
    items += [make_item(r, split, "unanswerable") for r in unans]
    uids = [it["uid"] for it in items]
    if len(set(uids)) != len(uids):
        raise RuntimeError(f"{split}: duplicate uids in frozen set")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval_config.yaml")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    seed = cfg.get("sample_seed", 42)

    load_split("train")  # download + checksum now, so GPU stages never hit the network for data
    state = StageState("prepare_data")
    with tracking.stage_run("prepare_data", params={"finqa_commit": FINQA_COMMIT, **cfg}, state=state):
        summary = {}
        for split, n, n_un in (
            ("test", cfg.get("test_set_size"), cfg["refusal_set_size"]),
            ("dev", cfg.get("dev_set_size"), cfg.get("dev_refusal_set_size", 150)),
        ):
            items = build_items(split, n, n_un, seed)
            path = EVAL_SETS_DIR / f"{split}_items.jsonl"
            write_jsonl(path, items)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            n_ans = sum(it["question_type"] == "answerable" for it in items)
            summary[split] = {"answerable": n_ans, "unanswerable": len(items) - n_ans, "sha256": digest}
            print(f"{split}: {n_ans} answerable + {len(items) - n_ans} unanswerable → {path} ({digest[:12]})")
            tracking.log_metrics({f"{split}_answerable": n_ans, f"{split}_unanswerable": len(items) - n_ans})
            tracking.log_artifact(path, "eval_sets")
        tracking.log_dict(summary, "eval_sets_summary.json")
    state.mark_done(summary=summary)


if __name__ == "__main__":
    main()
