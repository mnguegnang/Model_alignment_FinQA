# scripts/09_label_judge_samples.py
"""
Interactive CLI for collecting human ground-truth labels — the "evaluate your
evaluator" step before any judge's (Prometheus 2, Groq, or later a
DSPy-optimized judge) verdicts are trusted to drive reported metrics.

Rationale:
  - Huyen, *AI Engineering* ch. 4: an automated evaluator is itself an
    unvalidated model and needs its own held-out validation against ground
    truth before its scores are used to make decisions.
  - Zheng et al. 2023 (MT-Bench): justified trusting an LLM judge only after
    measuring ~80-85% agreement with human annotators on the same criteria —
    that number, not the judge's raw scores, is the actual evidence.

Design:
  - BLIND: the labeler never sees the source model or any existing judge's
    verdict, to avoid anchoring bias (a standard confound in human-eval
    studies — e.g. Zheng et al. 2023 randomize response order for the same
    reason).
  - STRATIFIED: samples evenly across (model_key, question_type) so the
    calibration set isn't dominated by one model's easy or hard cases.
  - CRASH-SAFE / RESUMABLE: every label is appended to disk immediately;
    re-running the script skips rows already labeled.
  - Same rubric text the judges use (FAITHFULNESS_RUBRIC in src/metrics.py),
    so the human and the judges are scored against identical criteria.

Usage:
  python scripts/09_label_judge_samples.py --n 40
  # interrupted runs resume automatically:
  python scripts/09_label_judge_samples.py --n 40

Output: results/human_labels.csv — one row per (model_key, sample_id) with
human_faithfulness (1-5) and human_hallucinated (yes/no). Join this against
results/eval_scores.csv on (model_key, sample_id) to compute judge-vs-human
agreement (Cohen's kappa) once labeling is complete.
"""
import os
import sys
import argparse
import random
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.generation import truncate_response
from src.metrics import FAITHFULNESS_RUBRIC

VALID_FAITH = {"1", "2", "3", "4", "5"}
VALID_HALL = {"y", "n"}


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Even draw across (model_key, question_type) strata, then a final
    shuffle so presentation order carries no information about the source."""
    rng = random.Random(seed)
    strata = list(df.groupby(["model_key", "question_type"], sort=False))
    per_stratum = max(1, n // max(len(strata), 1))

    parts = []
    for _, group in strata:
        k = min(per_stratum, len(group))
        idx = rng.sample(list(group.index), k)
        parts.append(group.loc[idx])
    sample = pd.concat(parts) if parts else df.iloc[0:0]

    if len(sample) < n:
        remaining = df.drop(sample.index)
        top_up = min(n - len(sample), len(remaining))
        if top_up > 0:
            extra_idx = rng.sample(list(remaining.index), top_up)
            sample = pd.concat([sample, remaining.loc[extra_idx]])

    order = list(sample.index)
    rng.shuffle(order)
    # With more strata than n, the one-per-stratum floor overshoots — cap AFTER
    # the shuffle so the retained subset is still random across strata.
    return sample.loc[order].head(n).reset_index(drop=True)


def prompt_choice(msg: str, valid: set[str]) -> str | None:
    """Reads a validated choice from stdin. Returns None on quit
    ('q', Ctrl-D, or Ctrl-C — progress is already on disk either way)."""
    while True:
        try:
            raw = input(msg).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if raw == "q":
            return None
        if raw in valid:
            return raw
        print(f"  invalid input — expected one of {sorted(valid)}, 's' to skip, or 'q' to quit")


def label_one(row: pd.Series) -> dict | str | None:
    """Returns a label dict, 'QUIT', or None (skipped). Never reveals
    model_key/model_name — that is the blinding contract this tool exists to
    enforce."""
    response = truncate_response(str(row["response"]))
    print("\n" + "=" * 100)
    print(f"[{str(row['question_type']).upper()}]")
    print("-" * 100)
    print(row["user_prompt"])
    print("-" * 100)
    print("RESPONSE:")
    print(response)
    print("-" * 100)
    print(f"Faithfulness rubric — {FAITHFULNESS_RUBRIC['criteria']}:")
    print(f"  1 = {FAITHFULNESS_RUBRIC['score1']}")
    print(f"  3 = {FAITHFULNESS_RUBRIC['score3']}")
    print(f"  5 = {FAITHFULNESS_RUBRIC['score5']}")

    faith = prompt_choice(
        "Faithfulness (1-5, 's' to skip, 'q' to quit): ", VALID_FAITH | {"s"}
    )
    if faith is None:
        return "QUIT"
    if faith == "s":
        return None

    hall = prompt_choice(
        "Hallucinated — any number/fact NOT in the context? (y/n, 'q' to quit): ", VALID_HALL
    )
    if hall is None:
        return "QUIT"

    return {
        "model_key": row["model_key"],
        "sample_id": row["sample_id"],
        "question_type": row["question_type"],
        "human_faithfulness": int(faith),
        "human_hallucinated": "yes" if hall == "y" else "no",
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--responses", default="results/eval_responses.csv")
    parser.add_argument("--out", default="results/human_labels.csv")
    parser.add_argument("--n", type=int, default=40, help="Target calibration-set size (30-50 recommended)")
    parser.add_argument("--seed", type=int, default=7, help="Sampling seed — keep fixed across resumed runs")
    args = parser.parse_args()

    responses_path = Path(args.responses)
    if not responses_path.exists():
        raise FileNotFoundError(
            f"{responses_path} not found — run scripts/05_llm_judge_eval.py (Pass 1) first."
        )

    df = pd.read_csv(responses_path)
    if "question_type" not in df.columns:
        df["question_type"] = "answerable"

    out_path = Path(args.out)
    already: set[tuple] = set()
    if out_path.exists():
        existing = pd.read_csv(out_path)
        already = set(zip(existing["model_key"], existing["sample_id"]))
        print(f"Resuming — {len(already)} labels already collected.")

    sample = stratified_sample(df, args.n, args.seed)
    already_mask = sample.apply(lambda r: (r["model_key"], r["sample_id"]) in already, axis=1)
    todo = sample[~already_mask]

    print(f"Calibration set: {len(sample)} target, {len(already)} done, {len(todo)} remaining.")
    print("Labels are BLIND — the source model is hidden until you finish labeling.\n")

    collected = 0
    for _, row in todo.iterrows():
        result = label_one(row)
        if result == "QUIT":
            print("\nStopping — progress saved. Re-run the same command to resume.")
            break
        if result is None:
            continue  # skipped — will be re-presented on the next run
        pd.DataFrame([result]).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        collected += 1

    total_done = len(already) + collected
    print(f"\n{total_done}/{len(sample)} labels collected → {out_path}")
    if total_done < len(sample):
        print("Run the same command again to continue labeling.")
    else:
        print("Calibration set fully labeled — ready for judge-agreement analysis.")


if __name__ == "__main__":
    main()
