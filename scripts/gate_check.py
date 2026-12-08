"""
Stage gate — stop the pipeline before spending GPU hours on a bad model.

  python scripts/gate_check.py --split dev --model sft \
      --min-eot 0.99 --max-runaway 0.01 --max-false-refusal 0.03

Reads results/<split>/scores.csv (07). Exit code 0 = pass, 1 = fail, with the
failing checks printed and logged to MLflow. Thresholds are fixed in
run_pipeline.sh before any run (pre-registered), not tuned on results.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.runtime import chdir_root  # noqa: E402


def evaluate_gate(df, min_eot: float, max_runaway: float, max_false_refusal: float, min_n: int) -> tuple[bool, dict]:
    a = df[df["question_type"] == "answerable"]
    stats = {
        "n": int(len(df)),
        "eot_rate": float((df["stop_reason"] == "eot").mean()) if len(df) else 0.0,
        "runaway_rate": float(df["runaway"].astype(bool).mean()) if len(df) else 1.0,
        "false_refusal_rate": float(a["refused"].astype(bool).mean()) if len(a) else 0.0,
    }
    checks = {
        "n": stats["n"] >= min_n,
        "eot_rate": stats["eot_rate"] >= min_eot,
        "runaway_rate": stats["runaway_rate"] <= max_runaway,
        "false_refusal_rate": stats["false_refusal_rate"] <= max_false_refusal,
    }
    return all(checks.values()), {"stats": stats, "checks": checks}


def main() -> None:
    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("--split", default="dev")
    p.add_argument("--model", required=True)
    p.add_argument("--min-eot", type=float, default=0.99)
    p.add_argument("--max-runaway", type=float, default=0.01)
    p.add_argument("--max-false-refusal", type=float, default=0.03)
    p.add_argument("--min-n", type=int, default=100)
    a = p.parse_args()
    chdir_root()
    df = pd.read_csv(Path("results") / a.split / "scores.csv")
    df = df[df["model_key"] == a.model]
    ok, info = evaluate_gate(df, a.min_eot, a.max_runaway, a.max_false_refusal, a.min_n)
    with tracking.stage_run(f"gate_{a.split}_{a.model}"):
        tracking.log_metrics(info["stats"])
        tracking.set_tag_safe("gate_passed", str(ok))
    print(f"GATE {a.model}@{a.split}: {'PASS' if ok else 'FAIL'} {info}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
