# scripts/10_judge_calibration.py
"""
Judge calibration — "evaluate your evaluator" (Huyen, *AI Engineering* ch. 4;
Zheng et al. 2023, MT-Bench §4).

Compares three judges against the human labels collected with
scripts/09_label_judge_samples.py:

  1. Prometheus 2   — verdicts already in results/eval_scores.csv
  2. DSPy judge (baseline)   — DSPyJudge with its hand-written signature
  3. DSPy judge (optimized)  — DSPyJudge compiled with BootstrapFewShot against
     judge_metric, whose target is AGREEMENT WITH THE HUMAN LABEL — the one
     optimisation in this project aimed at "match the human", not "match exe_ans"

Agreement is reported as Cohen's kappa (binary hallucination verdict) and
quadratic-weighted kappa (ordinal 1-5 faithfulness), both with 95% bootstrap
CIs — raw accuracy is inflated by chance agreement under class imbalance.
Landis & Koch (1977) benchmarks: <0.2 slight, 0.2-0.4 fair, 0.4-0.6 moderate,
0.6-0.8 substantial, >0.8 almost perfect.

The human train slice (demos for the optimiser) and the held-out slice
(scoring) are disjoint; Prometheus is scored on the SAME held-out slice for a
fair comparison. With ~40 labels the held-out set is small (~25) — the CIs
will be wide; treat the result as directional.

Usage:
  # Prometheus vs human only (no LM needed):
  python scripts/10_judge_calibration.py --skip-dspy

  # Full three-way comparison (local vLLM or Groq task model):
  python scripts/10_judge_calibration.py --task-lm groq/llama-3.3-70b-versatile --num-threads 1
  python scripts/10_judge_calibration.py --task-lm openai/llama3-finqa \
      --api-base http://localhost:8000/v1 --api-key EMPTY

Artifacts:
  models/dspy/judge_program.json       — optimised judge (DSPyJudge().load(...))
  configs/dspy_judge_prompt.md         — human-readable optimised judge prompt
  results/judge_calibration.json       — kappa table for all judges
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import sys
import json
import random
import argparse
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.metrics import cohen_kappa, weighted_kappa, kappa_bootstrap_ci


# ── Data assembly ─────────────────────────────────────────────────────────────

def load_joined(labels_path: str, responses_path: str, scores_path: str) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    responses = pd.read_csv(responses_path)
    keys = ["model_key", "sample_id"]

    joined = labels.merge(
        responses[keys + ["user_prompt", "response"]], on=keys, how="inner"
    )
    dropped = len(labels) - len(joined)
    if dropped:
        print(f"WARNING: {dropped} labels had no matching response row — dropped.")

    if Path(scores_path).exists():
        scores = pd.read_csv(scores_path)
        joined = joined.merge(
            scores[keys + ["faithfulness", "hallucination"]].rename(
                columns={"faithfulness": "prom_faithfulness", "hallucination": "prom_hallucination"}
            ),
            on=keys, how="left",
        )
    else:
        print(f"NOTE: {scores_path} not found — Prometheus comparison will be skipped.")
        joined["prom_faithfulness"] = -1
        joined["prom_hallucination"] = "error"
    return joined


def stratified_split(df: pd.DataFrame, train_fraction: float, seed: int):
    """Train/held-out split stratified by human_hallucinated so both classes
    appear on both sides."""
    rng = random.Random(seed)
    train_idx: list = []
    for _, group in df.groupby("human_hallucinated"):
        idx = list(group.index)
        rng.shuffle(idx)
        train_idx += idx[: max(1, int(round(len(idx) * train_fraction)))]
    train = df.loc[sorted(train_idx)]
    heldout = df.drop(index=train_idx)
    return train, heldout


# ── Agreement computation ─────────────────────────────────────────────────────

def agreement_row(name: str, human_hall, judge_hall, human_faith, judge_faith) -> dict:
    """Kappa statistics for one judge on paired (human, judge) verdicts.
    Faithfulness pairs where the judge errored (score -1 / None) are excluded."""
    n = len(human_hall)
    raw = sum(h == j for h, j in zip(human_hall, judge_hall)) / n if n else float("nan")
    k_hall = cohen_kappa(human_hall, judge_hall)
    lo, hi = kappa_bootstrap_ci(human_hall, judge_hall)

    faith_pairs = [
        (int(h), int(j)) for h, j in zip(human_faith, judge_faith)
        if j is not None and 1 <= int(j) <= 5
    ]
    if faith_pairs:
        h_f, j_f = zip(*faith_pairs)
        k_faith = weighted_kappa(h_f, j_f)
    else:
        k_faith = float("nan")

    return {
        "judge": name,
        "n": n,
        "hallucination_kappa": round(k_hall, 3),
        "hallucination_kappa_ci95": [round(lo, 3), round(hi, 3)],
        "hallucination_raw_agreement_pct": round(100 * raw, 1),
        "faithfulness_weighted_kappa": round(k_faith, 3) if k_faith == k_faith else None,
        "n_faithfulness_pairs": len(faith_pairs),
    }


def run_dspy_judge(judge, df: pd.DataFrame) -> tuple[list, list]:
    """Runs a DSPyJudge over labeled rows; returns (hallucinated verdicts,
    faithfulness scores) aligned with df. Per-example failures become
    (True, None) — treating an unparseable verdict as a hallucination call
    is the conservative default, and None drops it from the kappa_faith pairs."""
    from src.dspy_program import split_user_prompt

    halls, faiths = [], []
    for _, row in df.iterrows():
        context, question = split_user_prompt(row["user_prompt"])
        try:
            pred = judge(context=context, question=question, response=str(row["response"]))
            halls.append(bool(pred.hallucinated))
            faiths.append(int(pred.faithfulness))
        except Exception as e:
            print(f"  judge error on ({row['model_key']}, {row['sample_id']}): {e}")
            halls.append(True)
            faiths.append(None)
    return halls, faiths


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--labels", default="results/human_labels.csv")
    parser.add_argument("--responses", default="results/eval_responses.csv")
    parser.add_argument("--scores", default="results/eval_scores.csv")
    parser.add_argument("--task-lm", default=None,
                        help="LiteLLM model string for the DSPy judge (see scripts/08)")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--skip-dspy", action="store_true",
                        help="Only compute Prometheus-vs-human agreement (no LM calls)")
    parser.add_argument("--train-fraction", type=float, default=0.4,
                        help="Fraction of labels used as optimiser demos (rest is held out)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--max-demos", type=int, default=4)
    parser.add_argument("--out-dir", default="models/dspy")
    parser.add_argument("--prompt-export", default="configs/dspy_judge_prompt.md")
    parser.add_argument("--results-out", default="results/judge_calibration.json")
    args = parser.parse_args()

    load_dotenv()

    if not Path(args.labels).exists():
        raise FileNotFoundError(
            f"{args.labels} not found — collect human labels first:\n"
            "  python scripts/09_label_judge_samples.py --n 40"
        )

    df = load_joined(args.labels, args.responses, args.scores)
    print(f"{len(df)} human-labeled examples "
          f"({(df['human_hallucinated'] == 'yes').sum()} hallucinated per human).")
    if len(df) < 20:
        print("WARNING: fewer than 20 labels — kappa estimates will be very noisy; "
              "treat results as directional only.")

    human_hall_all = (df["human_hallucinated"].str.lower() == "yes").tolist()
    human_faith_all = df["human_faithfulness"].astype(int).tolist()

    rows = []

    # ── Prometheus vs human (all labeled rows) ────────────────────────────────
    prom_valid = df[df["prom_hallucination"].isin(["yes", "no"])]
    if len(prom_valid):
        rows.append(agreement_row(
            "prometheus (all labels)",
            (prom_valid["human_hallucinated"].str.lower() == "yes").tolist(),
            (prom_valid["prom_hallucination"] == "yes").tolist(),
            prom_valid["human_faithfulness"].astype(int).tolist(),
            prom_valid["prom_faithfulness"].tolist(),
        ))
    else:
        print("No valid Prometheus verdicts joined — skipping Prometheus comparison.")

    # ── DSPy judges on the held-out slice ─────────────────────────────────────
    if not args.skip_dspy:
        if not args.task_lm:
            raise SystemExit("--task-lm is required unless --skip-dspy is set.")

        import dspy
        from src.dspy_program import (
            DSPyJudge, judge_metric, build_judge_examples, configure_lm, export_prompt,
        )

        configure_lm(args.task_lm, api_base=args.api_base, api_key=args.api_key)
        print(f"\nDSPy judge LM: {args.task_lm}")

        train_df, heldout_df = stratified_split(df, args.train_fraction, args.seed)
        print(f"Split: {len(train_df)} train (optimiser demos) / {len(heldout_df)} held-out (scoring).")
        heldout_hall = (heldout_df["human_hallucinated"].str.lower() == "yes").tolist()
        heldout_faith = heldout_df["human_faithfulness"].astype(int).tolist()

        # Prometheus restricted to the same held-out slice — fair comparison
        prom_held = heldout_df[heldout_df["prom_hallucination"].isin(["yes", "no"])]
        if len(prom_held):
            rows.append(agreement_row(
                "prometheus (held-out slice)",
                (prom_held["human_hallucinated"].str.lower() == "yes").tolist(),
                (prom_held["prom_hallucination"] == "yes").tolist(),
                prom_held["human_faithfulness"].astype(int).tolist(),
                prom_held["prom_faithfulness"].tolist(),
            ))

        baseline_judge = DSPyJudge()
        print("\nRunning baseline DSPy judge on held-out labels...")
        hall_pred, faith_pred = run_dspy_judge(baseline_judge, heldout_df)
        rows.append(agreement_row(
            "dspy judge (baseline)", heldout_hall, hall_pred, heldout_faith, faith_pred))

        print("Optimising DSPy judge with BootstrapFewShot against human agreement...")
        train_examples = build_judge_examples(train_df.to_dict("records"))
        optimizer = dspy.BootstrapFewShot(
            metric=judge_metric,
            max_bootstrapped_demos=args.max_demos,
            max_labeled_demos=args.max_demos,
        )
        optimized_judge = optimizer.compile(DSPyJudge(), trainset=train_examples)

        print("Running optimised DSPy judge on held-out labels...")
        hall_pred_o, faith_pred_o = run_dspy_judge(optimized_judge, heldout_df)
        rows.append(agreement_row(
            "dspy judge (optimized)", heldout_hall, hall_pred_o, heldout_faith, faith_pred_o))

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        judge_path = out_dir / "judge_program.json"
        optimized_judge.save(str(judge_path))
        export_prompt(optimized_judge, args.prompt_export)
        print(f"\nOptimised judge   → {judge_path}")
        print(f"Judge prompt      → {args.prompt_export}")

    # ── Report ────────────────────────────────────────────────────────────────
    Path(args.results_out).parent.mkdir(exist_ok=True)
    with open(args.results_out, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"\nCalibration table → {args.results_out}")
    print("\n── Judge vs Human Agreement "
          "(kappa: <0.2 slight · 0.2-0.4 fair · 0.4-0.6 moderate · 0.6-0.8 substantial) ──")
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    print("\nDecision rule: report scores only from judges with hallucination kappa "
          "in the moderate band or above; below that, rely on the deterministic "
          "metrics (07_exact_match_eval.py).")


if __name__ == "__main__":
    main()
