"""
Stage 11 (P1-5) — choose the self-consistency threshold τ on FinQA DEV only.

Needs dev responses generated with self_consistency.enabled: true
(05_generate_responses.py --split dev). For the chosen model:
  1. AUROC of vote share against correctness of the majority answer, with a
     bootstrap CI. Abstention is adopted only if the CI excludes 0.5
     (the plan's hypothesis check); otherwise τ is not written.
  2. Risk–coverage curve over all observed τ; τ = the threshold with the lowest
     selective risk among those that keep coverage ≥ --min-coverage, a floor
     fixed in advance (default 0.90, H1 in RESULTS_REPORT.md). The old rule —
     smallest τ with risk ≤ --target-risk — let every answer through whenever
     the model's risk was already below the target (SFT: 23.7% < 25%), so
     --target-risk is now optional and only narrows the choice.
Writes results/abstention_tuning.json and results/risk_coverage_<model>.png.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import tracking  # noqa: E402
from src.evaluation import choose_tau_with_floor, load_responses, risk_coverage, score_rows  # noqa: E402
from src.resume import StageState, atomic_write_json  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402
from src.stats import auroc, bootstrap_stat  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--model", default="sft")
    parser.add_argument("--min-coverage", type=float, default=0.90)
    parser.add_argument("--target-risk", type=float, default=None)
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    items = {it["uid"]: it for it in read_jsonl(EVAL_SETS_DIR / "dev_items.jsonl")}
    path = Path(cfg["results_dir"]) / "responses" / "dev" / f"{args.model}.sc.jsonl"
    responses = [r for r in load_responses(cfg["results_dir"], "dev", args.model) if r.get("sc_samples")]
    if not responses:
        raise RuntimeError(f"{path}: no self-consistency samples — enable self_consistency and re-run 05 --split dev")

    scored = score_rows(items, responses, tau=None)
    a = scored[scored["question_type"] == "answerable"]
    share = a["sc_vote_share"].to_numpy(dtype=float)
    correct = a["sc_majority_correct"].to_numpy(dtype=bool)
    point, lo, hi = bootstrap_stat(len(share), lambda i: auroc(share[i], correct[i]))
    curve = risk_coverage(share, correct)
    useful = lo > 0.5
    tau = choose_tau_with_floor(curve, args.min_coverage, args.target_risk) if useful else None
    chosen = curve[curve["tau"] == tau].iloc[0].to_dict() if tau is not None else {}
    result = {
        "model": args.model,
        "split": "dev",
        "n": int(len(share)),
        "auroc": point,
        "auroc_ci95": [lo, hi],
        "vote_share_informative": bool(useful),
        "min_coverage": args.min_coverage,
        "target_risk": args.target_risk,
        "tau": tau,
        "dev_coverage_at_tau": chosen.get("coverage"),
        "dev_selective_risk_at_tau": chosen.get("selective_risk"),
        "dev_selective_risk_no_abstention": float(curve[curve["tau"] == 0.0]["selective_risk"].iloc[0]),
        "curve": curve.to_dict(orient="records"),
    }
    out = Path(cfg["results_dir"]) / "abstention_tuning.json"
    state = StageState("tune_abstention")
    with tracking.stage_run("tune_abstention", params={"model": args.model, "min_coverage": args.min_coverage, "target_risk": args.target_risk}, state=state):
        atomic_write_json(out, result)
        tracking.log_metrics({"auroc": point, "auroc_lo": lo, "auroc_hi": hi, **({"tau": tau} if tau is not None else {})})
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(curve["coverage"], curve["selective_risk"], marker=".")
            ax.axvline(args.min_coverage, linestyle="--", linewidth=1)
            if args.target_risk is not None:
                ax.axhline(args.target_risk, linestyle=":", linewidth=1)
            ax.set_xlabel("Coverage")
            ax.set_ylabel("Selective risk")
            ax.set_title(f"Risk-coverage on dev ({args.model}), AUROC {point:.2f} [{lo:.2f}, {hi:.2f}]")
            png = Path(cfg["results_dir"]) / f"risk_coverage_{args.model}.png"
            fig.tight_layout()
            fig.savefig(png, dpi=150)
            tracking.log_artifact(png)
        except ImportError:
            pass
    state.mark_done(tau=tau)
    print(f"AUROC {point:.3f} [{lo:.3f}, {hi:.3f}] — informative: {useful}; tau = {tau}")
    if chosen:
        print(
            f"dev at tau: coverage {chosen['coverage']:.3f}, selective risk {chosen['selective_risk']:.3f} "
            f"(no abstention: {result['dev_selective_risk_no_abstention']:.3f})"
        )
    elif useful:
        print(f"No tau keeps coverage >= {args.min_coverage}; abstention is NOT adopted.")
    if not useful:
        print("Vote share does not separate right from wrong on dev; abstention by agreement is NOT adopted.")
    np.set_printoptions(precision=3)


if __name__ == "__main__":
    main()
