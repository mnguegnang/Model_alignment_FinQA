"""Small helpers shared by the scripts: config loading, seeding, item records."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import yaml

from src.resume import PROJECT_ROOT

EVAL_SETS_DIR = PROJECT_ROOT / "data" / "processed"


def chdir_root() -> None:
    """Scripts use repo-relative paths from the configs; run from the root."""
    os.chdir(PROJECT_ROOT)


def load_config(path: str) -> dict:
    with open(PROJECT_ROOT / path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def slim_record(rec: dict) -> dict:
    """The fields every later stage needs; drops FinQA's retrieval fields."""
    qa = rec.get("qa", {})
    return {
        "id": rec.get("id"),
        "filename": rec.get("filename"),
        "pre_text": rec.get("pre_text", []),
        "post_text": rec.get("post_text", []),
        "table": rec.get("table", []),
        "qa": {
            "question": qa.get("question", ""),
            "program": qa.get("program", ""),
            "exe_ans": qa.get("exe_ans"),
            "gold_inds": qa.get("gold_inds", {}),
        },
    }


def make_item(rec: dict, split: str, question_type: str) -> dict:
    """An evaluation / sampling item. `uid` is unique per (split, id, type);
    the FinQA `id` and `split_index` allow an exact join back to the source."""
    from src.data_formatting import gold_evidence_ids

    utype = rec.get("unanswerable_type") if question_type != "answerable" else None
    source_id = rec.get("source_id", rec.get("id"))
    return {
        "uid": f"{split}:{source_id}:{utype or 'answerable'}",
        "split": split,
        "id": source_id,
        "split_index": rec.get("split_index"),
        "question_type": question_type,
        "unanswerable_type": utype,
        "ground_truth": None if utype else str(rec.get("qa", {}).get("exe_ans")),
        "gold_program": None if utype else rec.get("qa", {}).get("program"),
        "gold_evidence": [] if utype else gold_evidence_ids(rec),
        "record": slim_record(rec),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    from src.resume import atomic_write_text

    atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
