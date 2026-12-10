"""
Stage 7 — deterministic primary evaluation. No GPU, no judge, no network.

  python scripts/07_exact_match_eval.py --split test
  python scripts/07_exact_match_eval.py --split dev --variant gold_evidence   # H8

Inputs : data/processed/<split>_items.jsonl, results/responses/<split>/*.jsonl
Outputs: results/<split>/scores.csv        one row per (model, item)
         results/<split>/summary.csv       rates with 95% bootstrap CIs (src/evaluation.py)
         results/<split>/paired.csv        paired differences, McNemar p-values
         results/<split>/gates.json        pre-registered guardrails
         results/<split>/error_sample.csv  30 seeded failures per model for manual error analysis
         results/eval_responses.csv        (test) flat responses in the layout 09/10 read

Self-consistency τ (P1-5/H1) is read from results/abstention_tuning.json
(dev only, scripts/11_tune_abstention.py) or the config; consistency rules (H5)
from results/consistency_check.json (dev only, scripts/13_tune_consistency_check.py)
or the config. Neither is ever chosen on test. When either applies, the
abstaining variant is scored as '<model>+abstain' beside the unchanged greedy
rows, and paired.csv compares the two (src/evaluation.py).

--variant gold_evidence (H8): scores results/responses/<split>_gold_evidence/
and compares each model with its own full-context answers on the same items.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.evaluation import ABSTAIN_SUFFIX, load_responses, paired_comparisons, score_rows, summarize  # noqa: E402
from src.resume import StageState, atomic_write_json, read_json_if_exists  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402

PAIRS = [("base", "sft"), ("sft", "dpo"), ("dpo", "dpo_merged")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--variant", default=None, choices=["gold_evidence"])
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    import pandas as pd

    items = {it["uid"]: it for it in read_jsonl(EVAL_SETS_DIR / f"{args.split}_items.jsonl")}
    res = Path(cfg["results_dir"])
    name = args.split + (f"_{args.variant}" if args.variant else "")
    if args.variant == "gold_evidence":
        items = {u: it for u, it in items.items() if it["question_type"] == "answerable"}
    responses = []
    for key in cfg["models"]:
        rows = load_responses(res, name, key)
        if rows:
            if len({r["uid"] for r in rows}) < len(items):
                print(f"WARNING: {key} has {len(rows)}/{len(items)} responses — generation incomplete")
            responses += rows
    if not responses:
        raise FileNotFoundError(f"no responses under {res / 'responses' / name} — run 05_generate_responses.py")

    sc = cfg.get("self_consistency") or {}
    tuned = read_json_if_exists(res / "abstention_tuning.json")
    tau = sc.get("tau") if sc.get("tau") is not None else (tuned or {}).get("tau")
    cc = cfg.get("consistency_check") or {}
    tuned_cc = read_json_if_exists(res / "consistency_check.json")
    checks = cc.get("rules") if cc.get("rules") is not None else (tuned_cc or {}).get("adopted_rules", [])
    if args.split == "dev" or args.variant:
        tau, checks = None, []  # dev is where τ and the rules are chosen; score raw outputs there

    pairs = list(PAIRS)
    if args.variant == "gold_evidence":
        # same items, full context vs gold evidence only, per model
        full = []
        for key in {r["model_key"] for r in responses}:
            full += [
                dict(r, model_key=f"{key}@full_context")
                for r in load_responses(res, args.split, key)
                if r["uid"] in items
            ]
        responses += full
        pairs = [(f"{k}@full_context", k) for k in cfg["models"]]

    out = res / name
    out.mkdir(parents=True, exist_ok=True)
    state = StageState(f"score_{name}")
    with tracking.stage_run(f"score_{name}", params={"split": name, "tau": tau, "consistency_rules": checks}, state=state):
        scored = score_rows(items, responses, tau=tau, checks=checks)
        pairs += [(k, k + ABSTAIN_SUFFIX) for k in cfg["models"] if (scored["model_key"] == k + ABSTAIN_SUFFIX).any()]
        summary = summarize(scored)
        paired = paired_comparisons(scored, pairs)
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

        if args.split == "test" and not args.variant:
            flat = pd.DataFrame([r for r in responses if not r["model_key"].endswith("@full_context")]).merge(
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
                        point = float(val.split("%")[0].split(" ")[0])
                        tracking.log_metrics({f"{k}.{col}": point / 100 if "%" in val else point})
                    except ValueError:
                        pass
        for fname in ("summary.csv", "paired.csv", "gates.json", "error_sample.csv"):
            tracking.log_artifact(out / fname, f"eval_{name}")
        tracking.log_table(summary, f"eval_{name}/summary_table.json")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(summary.drop(columns=["false_refusal_rate_point"], errors="ignore").T.to_string())
    print("\nPaired comparisons:\n" + paired.T.to_string())
    print("\nGates:", json.dumps(gates, indent=1))
    state.mark_done()


if __name__ == "__main__":
    main()
