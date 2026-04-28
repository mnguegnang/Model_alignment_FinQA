# scripts/06_visualize_results.py
"""
Generates two figures from evaluation artifacts:
  1. eval_scores_chart.png  — bar charts: Faithfulness, Reasoning Accuracy, Hallucination Rate
  2. training_curves.png    — SFT loss/accuracy + DPO loss/reward curves from trainer_state.json

Run after 05_llm_judge_eval.py has produced results/eval_scores.csv.
"""
import json
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.metrics import compute_summary_stats

# Consistent color palette across all charts
_PALETTE = {
    "Base (Llama-3-8B)": "#e74c3c",
    "SFT":               "#3498db",
    "SFT+DPO":           "#2ecc71",
}
_MODEL_ORDER = ["Base (Llama-3-8B)", "SFT", "SFT+DPO"]

_SFT_DIR = "models/sft_finqa_llama3"
_DPO_DIR = "models/dpo_finqa_llama3_aligned"


def _latest_trainer_state(model_dir: str) -> str:
    """Return trainer_state.json from the highest-numbered checkpoint dir."""
    checkpoints = sorted(
        Path(model_dir).glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    if not checkpoints:
        raise FileNotFoundError(
            f"No checkpoint with trainer_state.json found in '{model_dir}'. "
            "Run training first."
        )
    return str(checkpoints[-1])


# ── Figure 1: Evaluation scores ───────────────────────────────────────────────

def plot_eval_scores(df: pd.DataFrame, save_dir: Path) -> None:
    summary = compute_summary_stats(df)
    models  = [m for m in _MODEL_ORDER if m in summary]
    colors  = [_PALETTE.get(m, "#95a5a6") for m in models]

    faith_means  = [summary[m]["faithfulness_mean"]        for m in models]
    faith_stds   = [summary[m]["faithfulness_std"]         for m in models]
    reason_means = [summary[m]["reasoning_accuracy_mean"]  for m in models]
    reason_stds  = [summary[m]["reasoning_accuracy_std"]   for m in models]
    hall_rates   = [summary[m]["hallucination_rate_pct"]   for m in models]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        "LLM-as-a-Judge Evaluation — Base vs SFT vs SFT+DPO\n"
        "Judge: Llama-3.3-70B via Groq  |  n=100 FinQA test samples  |  Zheng et al. (2023)",
        fontsize=11, fontweight="bold", y=1.02,
    )

    bar_kw = {"edgecolor": "white", "linewidth": 1.5}

    # Chart 1 — Faithfulness
    bars = axes[0].bar(models, faith_means, yerr=faith_stds, color=colors, capsize=5, **bar_kw)
    axes[0].set_title("Faithfulness to Context\n(↑ higher is better)", fontweight="bold")
    axes[0].set_ylabel("Score (1–5)")
    axes[0].set_ylim(0, 5.8)
    _label_bars(axes[0], bars, faith_means, fmt="{:.2f}")

    # Chart 2 — Reasoning Accuracy
    bars = axes[1].bar(models, reason_means, yerr=reason_stds, color=colors, capsize=5, **bar_kw)
    axes[1].set_title("Reasoning Accuracy\n(↑ higher is better)", fontweight="bold")
    axes[1].set_ylabel("Score (1–5)")
    axes[1].set_ylim(0, 5.8)
    _label_bars(axes[1], bars, reason_means, fmt="{:.2f}")

    # Chart 3 — Hallucination Rate
    bars = axes[2].bar(models, hall_rates, color=colors, **bar_kw)
    axes[2].set_title("Hallucination Rate\n(↓ lower is better)", fontweight="bold")
    axes[2].set_ylabel("Rate (%)")
    axes[2].set_ylim(0, 105)
    axes[2].yaxis.set_major_formatter(mticker.PercentFormatter())
    _label_bars(axes[2], bars, hall_rates, fmt="{:.1f}%")

    for ax in axes:
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=12, ha="right", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    out = save_dir / "eval_scores_chart.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Eval chart saved → {out}")


def _label_bars(ax, bars, values, fmt: str) -> None:
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.08,
            fmt.format(val),
            ha="center", va="bottom", fontweight="bold", fontsize=9,
        )


# ── Figure 2: Training curves ─────────────────────────────────────────────────

def plot_training_curves(save_dir: Path) -> None:
    sft_state = _latest_trainer_state(_SFT_DIR)
    dpo_state = _latest_trainer_state(_DPO_DIR)
    print(f"Using SFT state:  {sft_state}")
    print(f"Using DPO state:  {dpo_state}")
    with open(sft_state) as f:
        sft = json.load(f)
    with open(dpo_state) as f:
        dpo = json.load(f)

    sft_logs = sft["log_history"]
    dpo_logs = dpo["log_history"]

    sft_steps  = [e["step"]                for e in sft_logs if "loss" in e]
    sft_loss   = [e["loss"]                for e in sft_logs if "loss" in e]
    sft_acc    = [e["mean_token_accuracy"] for e in sft_logs if "mean_token_accuracy" in e]

    dpo_steps  = [e["step"]               for e in dpo_logs if "loss" in e]
    dpo_loss   = [e["loss"]               for e in dpo_logs if "loss" in e]
    dpo_racc   = [e["rewards/accuracies"] for e in dpo_logs if "rewards/accuracies" in e]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training Dynamics", fontsize=12, fontweight="bold")

    # SFT
    ax1, ax1r = axes[0], axes[0].twinx()
    l1, = ax1.plot(sft_steps, sft_loss, color="#3498db", linewidth=2, label="Train Loss")
    l2, = ax1r.plot(sft_steps, sft_acc,  color="#e67e22", linewidth=2,
                    linestyle="--", label="Token Accuracy")
    ax1.set_xlabel("Training Steps")
    ax1.set_ylabel("Loss",           color="#3498db")
    ax1r.set_ylabel("Token Accuracy", color="#e67e22")
    ax1.set_title(
        f"SFT — {sft['num_train_epochs']} epochs, {sft['max_steps']} steps\n"
        f"Final loss: {sft_loss[-1]:.3f}  |  Final accuracy: {sft_acc[-1]:.3f}",
        fontweight="bold",
    )
    ax1.legend([l1, l2], [l.get_label() for l in [l1, l2]], loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1r.spines["top"].set_visible(False)

    # DPO
    ax2, ax2r = axes[1], axes[1].twinx()
    l3, = ax2.plot(dpo_steps, dpo_loss, color="#2ecc71", linewidth=2, label="DPO Loss")
    l4, = ax2r.plot(dpo_steps, dpo_racc, color="#9b59b6", linewidth=2,
                    linestyle="--", label="Reward Accuracy")
    ax2.set_xlabel("Training Steps")
    ax2.set_ylabel("DPO Loss",         color="#2ecc71")
    ax2r.set_ylabel("Reward Accuracy", color="#9b59b6")
    ax2.set_title(
        f"DPO — {dpo['num_train_epochs']} epoch, {dpo['max_steps']} steps\n"
        f"Final loss: {dpo_loss[-1]:.3f}  |  Final reward acc: {dpo_racc[-1]:.3f}",
        fontweight="bold",
    )
    ax2.legend([l3, l4], [l.get_label() for l in [l3, l4]], loc="upper right")
    ax2.spines["top"].set_visible(False)
    ax2r.spines["top"].set_visible(False)

    plt.tight_layout()
    out = save_dir / "training_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    results_dir  = Path("results")
    scores_path  = results_dir / "eval_scores.csv"

    if not scores_path.exists():
        print(f"ERROR: {scores_path} not found. Run 05_llm_judge_eval.py first.")
        return

    df = pd.read_csv(scores_path)
    print(f"Loaded {len(df)} evaluation records.\n")

    valid = df[df["faithfulness"] > 0]
    print(valid.groupby("model_name")[["faithfulness", "reasoning_accuracy"]].describe().round(2))

    plot_eval_scores(df, results_dir)
    plot_training_curves(results_dir)

    print("\nAll visualizations saved to results/")


if __name__ == "__main__":
    main()
