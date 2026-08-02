# scripts/08_dspy_optimize.py
"""
DSPy prompt optimisation for FinQA with nested k-fold cross-validation
(https://dspy.ai).

WHY NESTED CV — the bug this replaces:
  The previous version passed `valset=devset` to MIPROv2 and then reported the
  optimised score on that same devset. MIPROv2 selects its best candidate by
  the valset, so that number was optimistically biased — the selection bias
  analysed in Cawley & Talbot (2010, JMLR 11:2079-2107, §3-4) and what Hastie,
  Tibshirani & Friedman call "the wrong way to do cross-validation"
  (*ESL* 2nd ed. §7.10.2). Varma & Simon (2006, BMC Bioinformatics 7:91) show
  a nested protocol restores a near-unbiased estimate.

PROTOCOL (mode=cv, the default):
  Outer k folds over a pool drawn ENTIRELY from the FinQA train split.
  For each fold i:
      inner train/val  ← the other k-1 folds (val sized for MIPROv2's budget)
      optimise         ← MIPROv2 / BootstrapFewShot on inner train, selecting on inner val
      score            ← held-out fold i, never seen by the optimiser
  Aggregate the k held-out scores → unbiased estimate of the *procedure*, with
  fold-to-fold variance. Then refit on the whole pool to produce the shipped
  program (ESL §7.10: CV estimates the procedure's error; the deliverable is
  refit on all data).

  Note on significance: per-fold CV scores are not independent, so a naive
  k-fold paired t-test has inflated Type I error (Dietterich 1998, *Neural
  Computation* 10(7):1895-1923). This script reports a paired percentile
  bootstrap over pooled per-example differences instead, and prints per-fold
  numbers so the spread is visible.

METRIC: graded deterministic composite (src/dspy_program.finqa_metric) — FinQA
  execution accuracy AND program accuracy (Chen et al. 2021, arXiv:2109.00122
  §5), with fabricated figures capped below an honest refusal.

BUDGET (verified against dspy 3.2.1 source):
  auto="medium" → AUTO_RUN_SETTINGS n=12, val_size=300;
  num_trials = max(2·num_vars·log2(n), 1.5·n) = 18 for this single-predictor
  program; with minibatch_size=35 and a full eval every 5 trials that is ~2.4k
  task-LM calls per optimisation run, so k=5 plus the final refit ≈ 15k calls
  (roughly 2-6h on one RTX 4090 serving the model through vLLM).

Usage — nested 5-fold CV with MIPROv2 medium against the local model:
  python -m vllm.entrypoints.openai.api_server \
      --model ./models/llama3-8b-finqa-dpo-merged \
      --served-model-name llama3-finqa --port 8000 &

  python scripts/08_dspy_optimize.py \
      --task-lm openai/llama3-finqa --api-base http://localhost:8000/v1 --api-key EMPTY \
      --optimizer mipro --auto medium --k 5 \
      --prompt-lm groq/llama-3.3-70b-versatile

Cheap smoke test (2 folds, light budget, tiny pool):
  python scripts/08_dspy_optimize.py --task-lm groq/llama-3.1-8b-instant \
      --optimizer bootstrap --k 2 --max-folds 1 --pool-size 20 --num-threads 1
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
import sys
import json
import argparse
import statistics
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import dspy

from src.dspy_program import (
    FinQAProgram, finqa_metric, build_optimization_pool, build_dspy_datasets,
    stratified_folds, configure_lm, export_prompt,
)
from src.metrics import bootstrap_ci


# ── Pre-flight & evaluation ───────────────────────────────────────────────────

# finqa_metric returns values in [0, 1]; a negative sentinel therefore marks an
# example whose LM call raised (expired key, unreachable endpoint, bad model
# name) rather than one the program genuinely got wrong.
FAILURE_SENTINEL = -1.0


def preflight_lm_check(lm, task_lm: str, api_base: str | None) -> None:
    """
    One cheap LM call before committing to a multi-hour run.

    Without this, an infrastructure failure is indistinguishable from a
    negative result: every call errors, every example scores 0, and the run
    prints a tidy "0.0% — no reliable improvement" table hours later. Observed
    for real on this project (expired Groq key; and an unreachable vLLM port).
    """
    print("Pre-flight: probing the task LM ...")
    try:
        reply = lm("Reply with the single word: ready")
    except Exception as e:                       # noqa: BLE001 — must report any failure
        print(f"\nPRE-FLIGHT FAILED — the task LM is not usable:\n  {type(e).__name__}: {e}\n")
        print("Common causes:")
        if api_base:
            print(f"  - Nothing is serving {api_base} (start vLLM and wait for readiness:")
            print("      until curl -sf <api_base>/models >/dev/null; do sleep 5; done)")
            print(f"  - --task-lm '{task_lm}' does not match the server's --served-model-name")
        else:
            print("  - Expired or missing API key (check GROQ_API_KEY in .env)")
            print(f"  - Model '{task_lm}' unavailable to this account")
        print("\nAborting before starting a long run.")
        sys.exit(2)

    text = reply[0] if isinstance(reply, list) and reply else str(reply)
    print(f"Pre-flight OK — LM responded: {str(text).strip()[:60]!r}\n")


def evaluate_program(
    program, devset, num_threads: int, label: str,
    quiet: bool = False, max_failure_rate: float = 0.1,
) -> list[float]:
    """
    Runs dspy.Evaluate and returns per-example scores (robust to the
    EvaluationResult/float return-type change across DSPy versions).

    Examples whose LM call raised are scored with FAILURE_SENTINEL and counted
    separately: beyond `max_failure_rate` the run aborts rather than reporting
    a misleading score built mostly from errors.
    """
    evaluator = dspy.Evaluate(
        devset=devset,
        metric=finqa_metric,
        num_threads=num_threads,
        display_progress=not quiet,
        return_all_scores=True,
        provide_traceback=True,
        failure_score=FAILURE_SENTINEL,
    )
    result = evaluator(program)

    if hasattr(result, "results"):            # DSPy >= 3.x: EvaluationResult
        scores = [float(score) for *_ignored, score in result.results]
    elif isinstance(result, tuple):           # (score, all_scores)
        scores = [float(s) for s in result[1]]
    else:                                     # bare aggregate — no per-example scores
        scores = [float(result) / 100.0] * len(devset)

    n_failed = sum(1 for s in scores if s < 0)
    if scores and n_failed / len(scores) > max_failure_rate:
        raise RuntimeError(
            f"[{label}] {n_failed}/{len(scores)} evaluations FAILED with LM errors "
            f"(> {max_failure_rate:.0%} threshold). This is an infrastructure problem "
            "(expired key, unreachable endpoint, model name mismatch), not a model "
            "result — refusing to report a score. Re-run after fixing the LM."
        )
    if n_failed:
        print(f"  WARNING: {n_failed}/{len(scores)} examples errored; counting them as 0.")
    scores = [max(s, 0.0) for s in scores]

    if not quiet:
        mean = 100.0 * sum(scores) / max(len(scores), 1)
        lo, hi = bootstrap_ci(scores)
        print(f"[{label}] metric = {mean:.1f}%  "
              f"(95% CI [{lo * 100:.1f}, {hi * 100:.1f}], n={len(scores)})")
    return scores


def build_optimizer(args):
    """Fresh optimiser instance per fold — optimisers carry state, so reusing
    one across folds would leak information between them."""
    if args.optimizer == "bootstrap":
        return dspy.BootstrapFewShot(
            metric=finqa_metric,
            max_bootstrapped_demos=args.max_demos,
            max_labeled_demos=args.max_demos,
        )
    if args.optimizer == "bootstrap-rs":
        return dspy.BootstrapFewShotWithRandomSearch(
            metric=finqa_metric,
            max_bootstrapped_demos=args.max_demos,
            max_labeled_demos=args.max_demos,
            num_candidate_programs=args.num_candidates,
            num_threads=args.num_threads,
        )
    if args.optimizer == "mipro":
        prompt_lm = None
        if args.prompt_lm:
            # Instruction proposal benefits from a stronger model than the task model
            prompt_lm = dspy.LM(args.prompt_lm, max_tokens=2048, temperature=0.7)
        return dspy.MIPROv2(
            metric=finqa_metric,
            auto=args.auto,
            prompt_model=prompt_lm,
            num_threads=args.num_threads,
            max_bootstrapped_demos=args.max_demos,
            max_labeled_demos=args.max_demos,
        )
    raise ValueError(f"Unknown optimizer: {args.optimizer}")


def compile_program(args, trainset, valset):
    """Compiles a fresh FinQAProgram on (trainset, valset)."""
    optimizer = build_optimizer(args)
    if args.optimizer == "mipro":
        return optimizer.compile(FinQAProgram(), trainset=trainset, valset=valset)
    # BootstrapFewShot variants take only a trainset
    return optimizer.compile(FinQAProgram(), trainset=trainset)


def inner_split(examples, inner_val_size: int):
    """Splits the k-1 training folds into the optimiser's own train/val.
    MIPROv2 selects candidates on `val`; neither touches the held-out fold."""
    val_size = min(inner_val_size, max(1, len(examples) // 2))
    return examples[:-val_size], examples[-val_size:]


# ── Nested cross-validation ───────────────────────────────────────────────────

def run_cross_validation(args, pool) -> dict:
    folds = stratified_folds(pool, args.k, args.seed)
    n_folds = min(args.max_folds, args.k) if args.max_folds else args.k

    fold_rows = []
    pooled_baseline: list[float] = []
    pooled_optimized: list[float] = []

    for fold_i in range(n_folds):
        held_out_idx = folds[fold_i]
        rest_idx = [i for j, fold in enumerate(folds) if j != fold_i for i in fold]
        held_out = [pool[i] for i in held_out_idx]
        rest = [pool[i] for i in rest_idx]
        inner_train, inner_val = inner_split(rest, args.inner_val_size)

        print(f"\n{'=' * 70}")
        print(f"  Fold {fold_i + 1}/{n_folds} — "
              f"inner train {len(inner_train)} / inner val {len(inner_val)} / "
              f"held-out {len(held_out)}")
        print(f"{'=' * 70}")

        baseline_scores = evaluate_program(
            FinQAProgram(), held_out, args.num_threads, f"fold {fold_i + 1} baseline")

        print(f"Compiling fold {fold_i + 1} with {args.optimizer}"
              f"{' (auto=' + args.auto + ')' if args.optimizer == 'mipro' else ''}...")
        optimized = compile_program(args, inner_train, inner_val)

        optimized_scores = evaluate_program(
            optimized, held_out, args.num_threads, f"fold {fold_i + 1} optimized")

        pooled_baseline.extend(baseline_scores)
        pooled_optimized.extend(optimized_scores)
        fold_rows.append({
            "fold": fold_i + 1,
            "n_held_out": len(held_out),
            "baseline_pct": round(100 * statistics.fmean(baseline_scores), 1),
            "optimized_pct": round(100 * statistics.fmean(optimized_scores), 1),
            "delta_pct": round(
                100 * (statistics.fmean(optimized_scores) - statistics.fmean(baseline_scores)), 1),
        })

    # Paired per-example differences (pooled over folds) — see Dietterich 1998
    # note in the module docstring on why this replaces a k-fold paired t-test.
    differences = [o - b for o, b in zip(pooled_optimized, pooled_baseline)]
    diff_lo, diff_hi = bootstrap_ci(differences)
    base_lo, base_hi = bootstrap_ci(pooled_baseline)
    opt_lo, opt_hi = bootstrap_ci(pooled_optimized)

    return {
        "folds": fold_rows,
        "n_folds_run": n_folds,
        "k": args.k,
        "n_examples_scored": len(pooled_baseline),
        "baseline_cv_pct": round(100 * statistics.fmean(pooled_baseline), 1),
        "baseline_cv_ci95": [round(100 * base_lo, 1), round(100 * base_hi, 1)],
        "optimized_cv_pct": round(100 * statistics.fmean(pooled_optimized), 1),
        "optimized_cv_ci95": [round(100 * opt_lo, 1), round(100 * opt_hi, 1)],
        "paired_delta_pct": round(100 * statistics.fmean(differences), 1),
        "paired_delta_ci95": [round(100 * diff_lo, 1), round(100 * diff_hi, 1)],
        "fold_std_pct": (round(statistics.stdev([r["optimized_pct"] for r in fold_rows]), 1)
                         if len(fold_rows) > 1 else None),
    }


def report(cv: dict) -> None:
    print(f"\n{'=' * 70}")
    print("  Nested cross-validation summary")
    print(f"{'=' * 70}")
    print(f"{'fold':>5} {'n':>5} {'baseline':>10} {'optimized':>10} {'delta':>8}")
    for row in cv["folds"]:
        print(f"{row['fold']:>5} {row['n_held_out']:>5} "
              f"{row['baseline_pct']:>9.1f}% {row['optimized_pct']:>9.1f}% "
              f"{row['delta_pct']:>+7.1f}%")

    print(f"\nbaseline  (CV): {cv['baseline_cv_pct']:.1f}%  95% CI {cv['baseline_cv_ci95']}")
    print(f"optimized (CV): {cv['optimized_cv_pct']:.1f}%  95% CI {cv['optimized_cv_ci95']}")
    print(f"paired delta  : {cv['paired_delta_pct']:+.1f}%  95% CI {cv['paired_delta_ci95']}")
    if cv["fold_std_pct"] is not None:
        print(f"fold-to-fold std of optimized score: {cv['fold_std_pct']:.1f}%")

    lo, hi = cv["paired_delta_ci95"]
    if lo > 0:
        print("\n→ The improvement's 95% CI excludes zero: the gain is unlikely to be noise.")
    elif hi < 0:
        print("\n→ The CI lies below zero: optimisation HURT on held-out data — do not ship it.")
    else:
        print("\n→ The CI spans zero: no reliable improvement demonstrated. Increase the "
              "pool/budget, or keep the baseline prompt.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--task-lm", required=True,
                        help="LiteLLM model string for the task model, e.g. "
                             "'openai/llama3-finqa' (vLLM) or 'groq/llama-3.1-8b-instant'")
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible endpoint (vLLM)")
    parser.add_argument("--api-key", default=None, help="API key for --api-base (vLLM: 'EMPTY')")
    parser.add_argument("--prompt-lm", default=None,
                        help="mipro only: stronger model for instruction proposal")
    parser.add_argument("--mode", choices=["cv", "single", "eval-only"], default="cv",
                        help="cv: nested k-fold (default). single: one disjoint "
                             "train/val/test split. eval-only: score the baseline "
                             "or --load program on the FinQA test devset.")
    parser.add_argument("--optimizer", choices=["bootstrap", "bootstrap-rs", "mipro"],
                        default="mipro")
    parser.add_argument("--auto", choices=["light", "medium", "heavy"], default="medium",
                        help="mipro search budget (medium: n=12, 18 trials)")
    parser.add_argument("--k", type=int, default=5, help="number of outer CV folds")
    parser.add_argument("--max-folds", type=int, default=None,
                        help="run only the first N folds (smoke tests / budget caps)")
    parser.add_argument("--pool-size", type=int, default=750,
                        help="CV pool size, drawn from the FinQA TRAIN split")
    parser.add_argument("--inner-val-size", type=int, default=300,
                        help="optimiser's selection set per fold (MIPROv2 medium wants ~300)")
    parser.add_argument("--dev-size", type=int, default=200,
                        help="eval-only/single: dev set size from the FinQA test split")
    parser.add_argument("--refusal-fraction", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-demos", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=8, help="bootstrap-rs only")
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--skip-final-refit", action="store_true",
                        help="report CV only; do not train the shipped program")
    parser.add_argument("--skip-preflight", action="store_true",
                        help="skip the one-call LM reachability probe (not recommended)")
    parser.add_argument("--load", default=None, help="program state to evaluate/continue from")
    parser.add_argument("--out-dir", default="models/dspy")
    parser.add_argument("--prompt-export", default="configs/dspy_optimized_prompt.md")
    args = parser.parse_args()

    load_dotenv()
    lm = configure_lm(args.task_lm, api_base=args.api_base, api_key=args.api_key)
    print(f"Task LM: {args.task_lm}" + (f" @ {args.api_base}" if args.api_base else ""))
    if not args.skip_preflight:
        preflight_lm_check(lm, args.task_lm, args.api_base)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── eval-only ─────────────────────────────────────────────────────────────
    if args.mode == "eval-only":
        _, devset = build_dspy_datasets(
            n_train=1, n_dev=args.dev_size,
            refusal_fraction=args.refusal_fraction, seed=args.seed,
        )
        program = FinQAProgram()
        if args.load:
            program.load(args.load)
            print(f"Loaded program state from {args.load}")
        evaluate_program(program, devset, args.num_threads, "eval-only")
        return

    # ── single disjoint 3-way split ───────────────────────────────────────────
    if args.mode == "single":
        pool = build_optimization_pool(
            n=args.pool_size, refusal_fraction=args.refusal_fraction, seed=args.seed)
        test_size = max(1, len(pool) // 5)
        test_split, remainder = pool[:test_size], pool[test_size:]
        inner_train, inner_val = inner_split(remainder, args.inner_val_size)
        print(f"single mode — train {len(inner_train)} / val {len(inner_val)} / "
              f"test {len(test_split)} (all from the FinQA train split)")

        baseline = evaluate_program(FinQAProgram(), test_split, args.num_threads, "baseline")
        optimized = compile_program(args, inner_train, inner_val)
        optimized_scores = evaluate_program(optimized, test_split, args.num_threads, "optimized")

        differences = [o - b for o, b in zip(optimized_scores, baseline)]
        lo, hi = bootstrap_ci(differences)
        summary = {
            "mode": "single",
            "baseline_pct": round(100 * statistics.fmean(baseline), 1),
            "optimized_pct": round(100 * statistics.fmean(optimized_scores), 1),
            "paired_delta_pct": round(100 * statistics.fmean(differences), 1),
            "paired_delta_ci95": [round(100 * lo, 1), round(100 * hi, 1)],
            "n_test": len(test_split),
        }
        optimized.save(str(out_dir / "finqa_program.json"))
        export_prompt(optimized, args.prompt_export)
        with open(out_dir / "optimization_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n{json.dumps(summary, indent=2)}")
        return

    # ── nested k-fold CV ──────────────────────────────────────────────────────
    pool = build_optimization_pool(
        n=args.pool_size, refusal_fraction=args.refusal_fraction, seed=args.seed)
    n_unans = sum(ex.question_type == "unanswerable" for ex in pool)
    print(f"CV pool: {len(pool)} examples from the FinQA TRAIN split "
          f"({n_unans} unanswerable). The FinQA test split is untouched.")

    cv = run_cross_validation(args, pool)
    report(cv)

    summary = {
        "mode": "nested-cv",
        "task_lm": args.task_lm,
        "optimizer": args.optimizer,
        "auto": args.auto if args.optimizer == "mipro" else None,
        "pool_size": len(pool),
        **cv,
    }

    # ── Final refit on the whole pool → the shipped program ───────────────────
    # ESL §7.10: CV estimates the error of the *procedure*; the artefact you
    # deploy is refit on all available data.
    if not args.skip_final_refit:
        print(f"\n{'=' * 70}")
        print("  Final refit on the full pool (this produces the shipped program)")
        print(f"{'=' * 70}")
        final_train, final_val = inner_split(pool, args.inner_val_size)
        final_program = compile_program(args, final_train, final_val)

        program_path = out_dir / "finqa_program.json"
        final_program.save(str(program_path))
        export_prompt(final_program, args.prompt_export)
        summary["final_program_path"] = str(program_path)
        print(f"\nOptimised program → {program_path}")
        print(f"Prompt export     → {args.prompt_export}")
        print("NOTE: the CV numbers above estimate this procedure's held-out "
              "performance; they are NOT a score of this particular artefact.")

    summary_path = out_dir / "optimization_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary           → {summary_path}")
    print("\nReuse:  program = FinQAProgram(); program.load('models/dspy/finqa_program.json')")


if __name__ == "__main__":
    main()
