# scripts/07_exact_match_eval.py
"""
Deterministic evaluation — no LLM judge, no GPU, no API.

FinQA provides executable ground truth (`exe_ans`), so the primary metric is
execution-answer exact match (the official FinQA metric, Chen et al. 2021).
Huyen, *AI Engineering* ch. 3–4: use exact/functional-correctness evaluation
whenever ground truth exists; reserve LLM judges for what cannot be computed.

Metrics per model (with 95% percentile-bootstrap CIs):
  - format_adherence   : response contains a parseable <answer> block or refusal
  - exact_match        : first extracted answer matches exe_ans (0.5% rel. tol.)
  - hallucination_rate : any number cited in <thought> absent from the context
                         (direct fabrication measure — replaces the old
                         "reasoning score <= 2" proxy)
  - runaway_rate       : degenerate multi-turn continuation detected pre-truncation
  - refusal metrics    : when the eval set contains an unanswerable split
                         (question_type column), refusal recall on unanswerable
                         and false-refusal rate on answerable questions

Input : results/eval_responses.csv  (from 05_llm_judge_eval.py Pass 1)
Output: results/exact_match_scores.csv   (one row per (model, sample))
        results/exact_match_summary.csv  (one row per model)
"""
import os
import sys
import json
import argparse
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.generation import truncate_response
from src.metrics import (
    extract_final_answer, answers_match, is_refusal,
    grounding_report, bootstrap_ci, extract_program, programs_match,
)


def score_row(row: pd.Series) -> dict:
    raw = str(row["response"])
    truncated = truncate_response(raw)
    answer = extract_final_answer(truncated)
    refused = is_refusal(truncated)
    question_type = row.get("question_type", "answerable")
    unanswerable = question_type == "unanswerable"

    grounding = grounding_report(truncated, row["user_prompt"])

    # Program accuracy — FinQA's second official metric (Chen et al. 2021 §5).
    # Requires the gold program; absent (older response files), it stays None
    # and is excluded from the summary rather than counted as a failure.
    gold_program = row.get("gold_program")
    predicted_program = extract_program(truncated)
    if unanswerable or not isinstance(gold_program, str) or not gold_program.strip():
        program_correct = None
    else:
        program_correct = programs_match(gold_program, predicted_program)

    if unanswerable:
        exact = refused          # correct behaviour is the refusal itself
        # Fabricating any answer to an unanswerable question is a hallucination,
        # even if every cited number is copied from the context.
        hallucinated = not refused
    else:
        exact = answers_match(str(row["ground_truth"]), answer)
        hallucinated = grounding["hallucinated"]

    return {
        "response_truncated": truncated,
        "extracted_answer": answer,
        "predicted_program": predicted_program,
        "format_ok": (answer is not None) or refused,
        "refused": refused,
        "exact_match": bool(exact),
        "program_correct": program_correct,
        "n_cited_numbers": grounding["n_cited"],
        "n_ungrounded_numbers": grounding["n_ungrounded"],
        "hallucinated": bool(hallucinated),
        "runaway_generation": len(truncated) < len(raw.strip()),
    }


def _pct_with_ci(series: pd.Series) -> str:
    vals = series.astype(float)
    lo, hi = bootstrap_ci(vals)
    return f"{vals.mean() * 100:5.1f}% [{lo * 100:.1f}, {hi * 100:.1f}]"


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, grp in scored.groupby("model_name", sort=False):
        answerable = grp[grp["question_type"] == "answerable"]
        unanswerable = grp[grp["question_type"] == "unanswerable"]
        row = {
            "model_name": model_name,
            "n": len(grp),
            "format_adherence": _pct_with_ci(grp["format_ok"]),
            "exact_match": _pct_with_ci(answerable["exact_match"]) if len(answerable) else "n/a",
            "hallucination_rate": _pct_with_ci(grp["hallucinated"]),
            "runaway_rate": _pct_with_ci(grp["runaway_generation"]),
        }
        # Program accuracy (FinQA's second official metric) — only when gold
        # programs were available for this run.
        scored_programs = answerable[answerable["program_correct"].notna()]
        if len(scored_programs):
            row["program_accuracy"] = _pct_with_ci(scored_programs["program_correct"])
            both = scored_programs["exact_match"] & scored_programs["program_correct"]
            row["answer_and_program"] = _pct_with_ci(both)
        if len(unanswerable):
            row["refusal_recall"] = _pct_with_ci(unanswerable["refused"])
        if len(answerable):
            row["false_refusal_rate"] = _pct_with_ci(answerable["refused"])
        rows.append(row)
    return pd.DataFrame(rows)


def attach_gold_programs(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Joins FinQA gold programs onto the responses by sample_id (the eval script
    indexes the test split positionally, so sample_id is the split index).
    A network/parse failure degrades gracefully: program accuracy is skipped
    rather than the whole evaluation failing.
    """
    if "gold_program" in df.columns:
        return df
    try:
        if source.startswith("http"):
            import requests
            data = requests.get(source, timeout=60).json()
        else:
            with open(source) as f:
                data = json.load(f)
        programs = {i: str(s.get("qa", {}).get("program", "") or "")
                    for i, s in enumerate(data)}
        df = df.copy()
        df["gold_program"] = df["sample_id"].map(programs)
        matched = df["gold_program"].notna().sum()
        print(f"Gold programs attached for {matched}/{len(df)} rows.")
    except Exception as e:      # noqa: BLE001 — diagnostic path, must not abort the eval
        print(f"NOTE: could not attach gold programs ({e}); "
              "program accuracy will be skipped.")
        df = df.copy()
        df["gold_program"] = None
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", default="results/eval_responses.csv",
                        help="CSV produced by 05_llm_judge_eval.py Pass 1")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument(
        "--finqa-test",
        default="https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/test.json",
        help="FinQA test split (URL or local path) used to attach gold programs "
             "for program accuracy; pass 'none' to skip.")
    args = parser.parse_args()

    responses_path = Path(args.responses)
    if not responses_path.exists():
        raise FileNotFoundError(
            f"{responses_path} not found — run scripts/05_llm_judge_eval.py first "
            "(Pass 1 alone is enough)."
        )

    df = pd.read_csv(responses_path)
    if "question_type" not in df.columns:
        df["question_type"] = "answerable"   # pre-refusal-split response files
    print(f"Loaded {len(df)} responses "
          f"({(df['question_type'] == 'unanswerable').sum()} unanswerable).")

    if args.finqa_test.lower() != "none":
        df = attach_gold_programs(df, args.finqa_test)
    elif "gold_program" not in df.columns:
        df["gold_program"] = None

    scores = df.apply(score_row, axis=1, result_type="expand")
    scored = pd.concat([df, scores], axis=1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    scores_path = out_dir / "exact_match_scores.csv"
    scored.drop(columns=["response_truncated"]).to_csv(scores_path, index=False)

    summary = summarize(scored)
    summary_path = out_dir / "exact_match_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"\nPer-sample scores → {scores_path}")
    print(f"Summary           → {summary_path}\n")
    print("── Deterministic Evaluation Summary (mean [95% bootstrap CI]) ──")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
