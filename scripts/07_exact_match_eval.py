"""
Stage 7 — deterministic primary evaluation. No GPU, no judge, no network.

  python scripts/07_exact_match_eval.py --split test

Inputs : data/processed/<split>_items.jsonl, results/responses/<split>/*.jsonl
Outputs: results/<split>/scores.csv        one row per (model, item)
         results/<split>/summary.csv       rates with 95% bootstrap CIs (src/evaluation.py)
         results/<split>/paired.csv        paired differences, McNemar p-values
         results/<split>/gates.json        pre-registered guardrails
         results/<split>/error_sample.csv  30 seeded failures per model for manual error analysis
         results/eval_responses.csv        (test) flat responses in the layout 09/10 read

Self-consistency τ (P1-5) is read from results/abstention_tuning.json
(dev only, scripts/11_tune_abstention.py) or the config; never chosen on test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.evaluation import paired_comparisons, score_rows, summarize  # noqa: E402
from src.resume import StageState, atomic_write_json, read_json_if_exists  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402

PAIRS = [("base", "sft"), ("sft", "dpo"), ("dpo", "dpo_merged")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    import pandas as pd

    items = {it["uid"]: it for it in read_jsonl(EVAL_SETS_DIR / f"{args.split}_items.jsonl")}
    res = Path(cfg["results_dir"])
    responses = []
    for key in cfg["models"]:
        p = res / "responses" / args.split / f"{key}.jsonl"
        if p.exists():
            rows = read_jsonl(p)
            if len({r["uid"] for r in rows}) < len(items):
                print(f"WARNING: {key} has {len(rows)}/{len(items)} responses — generation incomplete")
            responses += rows
    if not responses:
        raise FileNotFoundError(f"no responses under {res / 'responses' / args.split} — run 05_generate_responses.py")

    sc = cfg.get("self_consistency") or {}
    tuned = read_json_if_exists(res / "abstention_tuning.json")
    tau = sc.get("tau") if sc.get("tau") is not None else (tuned or {}).get("tau")
    if args.split == "dev":
        tau = None  # dev is where τ is chosen; score raw votes there

    out = res / args.split
    out.mkdir(parents=True, exist_ok=True)
    state = StageState(f"score_{args.split}")
    with tracking.stage_run(f"score_{args.split}", params={"split": args.split, "tau": tau}, state=state):
        scored = score_rows(items, responses, tau=tau)
        summary = summarize(scored)
        paired = paired_comparisons(scored, PAIRS)
        scored.to_csv(out / "scores.csv", index=False)
        summary.to_csv(out / "summary.csv", index=False)
        paired.to_csv(out / "paired.csv", index=False)

        # Pre-registered guardrail (P2-2): false refusal on answerable ≤ threshold.
        thr = cfg.get("false_refusal_threshold", 0.03)
        gates = {
            row["model_key"]: {
                "false_refusal_rate": row.get("false_refusal_rate_point"),
                "false_refusal_ok": (row.get("false_refusal_rate_point") or 0) <= thr,
            }
            for _, row in summary.iterrows()
        }
        atomic_write_json(out / "gates.json", {"threshold": thr, "models": gates})

        failures = scored[(scored["question_type"] == "answerable") & (scored["correct"] != True)]  # noqa: E712
        sample = failures.groupby("model_key", group_keys=False).apply(lambda g: g.sample(min(30, len(g)), random_state=0))
        sample.to_csv(out / "error_sample.csv", index=False)

        if args.split == "test":
            flat = pd.DataFrame(responses).merge(
                pd.DataFrame(
                    [
                        {"uid": u, "question_type": it["question_type"], "ground_truth": it["ground_truth"]}
                        for u, it in items.items()
                    ]
                ),
                on="uid",
            )
            flat.rename(columns={"uid": "sample_id"}).to_csv(res / "eval_responses.csv", index=False)

        for _, row in summary.iterrows():
            k = row["model_key"]
            for col, val in row.items():
                if isinstance(val, str) and val not in ("n/a",) and "[" in val:
                    try:
                        tracking.log_metrics({f"{k}.{col}": float(val.split("%")[0].split(" ")[0]) / 100})
                    except ValueError:
                        pass
        for name in ("summary.csv", "paired.csv", "gates.json", "error_sample.csv"):
            tracking.log_artifact(out / name, f"eval_{args.split}")
        tracking.log_table(summary, f"eval_{args.split}/summary_table.json")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(summary.drop(columns=["false_refusal_rate_point"], errors="ignore").T.to_string())
    print("\nPaired comparisons:\n" + paired.T.to_string())
    print("\nGates:", json.dumps(gates, indent=1))
    state.mark_done()


if __name__ == "__main__":
    main()
