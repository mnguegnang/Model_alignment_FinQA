"""
Stage 13 (H5, RESULTS_REPORT.md §6) — decide on FinQA DEV which
evidence–operand consistency rules withhold an answer. CPU only, no generation.

  python scripts/13_tune_consistency_check.py --model sft

Rules (src/metrics.py: consistency_flags):
  uncited_operand        a program operand occurs in neither the evidence lines
                         the model cited nor the question
  question_year_operand  a program operand equals a year named in the question

For each rule, and for every combination of rules, on the model's greedy dev
answers: how many wrong and right answers it flags, the coverage it costs,
selective risk before/after (paired bootstrap CI of the change), and how many
fabrications on unanswerable dev items it stops. A rule set is adopted when
selective risk falls (CI of the change below 0) and coverage drops by at most
--max-coverage-cost (default 0.02, i.e. 2 points). Among qualifying sets the
one with the lowest risk wins. Writes results/consistency_check.json; 07 then
applies the adopted rules once to test, as '<model>+abstain'.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import tracking  # noqa: E402
from src.evaluation import load_responses, score_rows  # noqa: E402
from src.metrics import CONSISTENCY_RULES  # noqa: E402
from src.resume import StageState, atomic_write_json  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402
from src.stats import fmt_ci, paired_diff_ci  # noqa: E402


def evaluate_rules(scored, rules: tuple[str, ...]) -> dict:
    a = scored[scored["question_type"] == "answerable"]
    u = scored[scored["question_type"] != "answerable"]
    answered = a["answered"].fillna(False).astype(bool).to_numpy()
    correct = a["correct"].fillna(False).astype(bool).to_numpy()
    flag = np.zeros(len(a), dtype=bool)
    for r in rules:
        flag |= a[f"flag_{r}"].fillna(False).astype(bool).to_numpy()
    flag &= answered
    kept = answered & ~flag

    def risk(ans):
        return lambda i: float((ans[i] & ~correct[i]).sum() / ans[i].sum()) if ans[i].sum() else float("nan")

    d_risk = paired_diff_ci(risk(answered), risk(kept), len(a))
    u_ans = u["answered"].fillna(False).astype(bool).to_numpy()
    u_flag = np.zeros(len(u), dtype=bool)
    for r in rules:
        u_flag |= u[f"flag_{r}"].fillna(False).astype(bool).to_numpy()
    wrong = answered & ~correct
    return {
        "rules": list(rules),
        "n_answerable": int(len(a)),
        "flagged_wrong": int((flag & wrong).sum()),
        "flagged_correct": int((flag & correct).sum()),
        "share_of_wrong_flagged": float((flag & wrong).sum() / max(1, wrong.sum())),
        "share_of_correct_flagged": float((flag & correct).sum() / max(1, correct.sum())),
        "coverage_before": float(answered.mean()),
        "coverage_after": float(kept.mean()),
        "coverage_cost": float(answered.mean() - kept.mean()),
        "selective_risk_before": risk(answered)(np.arange(len(a))),
        "selective_risk_after": risk(kept)(np.arange(len(a))),
        "selective_risk_change": d_risk[0],
        "selective_risk_change_ci95": [d_risk[1], d_risk[2]],
        "exact_match_change": float((correct & kept).mean() - correct.mean()),
        "unanswerable_fabrications_before": int(u_ans.sum()),
        "unanswerable_fabrications_stopped": int((u_ans & u_flag).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model", default="sft")
    parser.add_argument("--max-coverage-cost", type=float, default=0.02)
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    items = {it["uid"]: it for it in read_jsonl(EVAL_SETS_DIR / "dev_items.jsonl")}
    responses = load_responses(cfg["results_dir"], "dev", args.model)
    if not responses:
        raise FileNotFoundError(f"no dev responses for {args.model} — run 05_generate_responses.py --split dev")
    for r in responses:
        r.pop("sc_samples", None)  # greedy answers only: the rules are judged on what the model delivers
    scored = score_rows(items, responses)

    results = []
    for n in range(1, len(CONSISTENCY_RULES) + 1):
        for combo in itertools.combinations(CONSISTENCY_RULES, n):
            res = evaluate_rules(scored, combo)
            res["qualifies"] = bool(
                res["selective_risk_change_ci95"][1] < 0 and res["coverage_cost"] <= args.max_coverage_cost
            )
            results.append(res)
    ok = [r for r in results if r["qualifies"]]
    best = min(ok, key=lambda r: (r["selective_risk_after"], -r["coverage_after"])) if ok else None
    out = {
        "model": args.model,
        "split": "dev",
        "max_coverage_cost": args.max_coverage_cost,
        "adoption_rule": "selective-risk change CI below 0 and coverage cost <= max_coverage_cost; lowest risk wins",
        "adopted_rules": best["rules"] if best else [],
        "candidates": results,
    }
    state = StageState("tune_consistency")
    path = Path(cfg["results_dir"]) / "consistency_check.json"
    with tracking.stage_run("tune_consistency", params={"model": args.model, "max_coverage_cost": args.max_coverage_cost}, state=state):
        atomic_write_json(path, out)
        for r in results:
            tag = "+".join(r["rules"])
            tracking.log_metrics(
                {
                    f"{tag}.coverage_cost": r["coverage_cost"],
                    f"{tag}.selective_risk_change": r["selective_risk_change"],
                    f"{tag}.share_of_wrong_flagged": r["share_of_wrong_flagged"],
                }
            )
        tracking.log_artifact(path)
    state.mark_done(adopted_rules=out["adopted_rules"])

    for r in results:
        lo, hi = r["selective_risk_change_ci95"]
        print(
            f"{'+'.join(r['rules']):40s} flags {r['flagged_wrong']:3d} wrong / {r['flagged_correct']:3d} right | "
            f"coverage −{100 * r['coverage_cost']:.1f} pt | risk {100 * r['selective_risk_before']:.1f}% → "
            f"{100 * r['selective_risk_after']:.1f}% (Δ {fmt_ci(r['selective_risk_change'], lo, hi)}) | "
            f"unanswerable fabrications stopped {r['unanswerable_fabrications_stopped']}/{r['unanswerable_fabrications_before']}"
            f"{'  ✓ qualifies' if r['qualifies'] else ''}"
        )
    print("Adopted:", json.dumps(out["adopted_rules"]))


if __name__ == "__main__":
    main()
