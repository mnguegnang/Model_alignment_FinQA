"""
Stage 6 — figures from the deterministic evaluation and the training logs.

  results/<split>/headline.png  exact match, coverage, selective risk,
                                fabrication on unanswerable — 95% CIs
  results/training_curves.png   SFT / DPO loss and DPO reward accuracy
                                (trainer_state.json of the newest checkpoint)

Reads results/<split>/scores.csv from 07 and recomputes the CIs, so a figure
never shows a number the summary does not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src import tracking  # noqa: E402
from src.resume import last_checkpoint  # noqa: E402
from src.runtime import chdir_root, load_config  # noqa: E402
from src.stats import mean_ci, ratio_ci  # noqa: E402

PANELS = [
    ("exact_match", "Exact match (answerable)"),
    ("coverage", "Coverage (answerable)"),
    ("selective_risk", "Selective risk (lower is better)"),
    ("fabrication", "Fabrication on unanswerable (lower is better)"),
]


def headline(scored: pd.DataFrame, out: Path) -> Path:
    keys = list(dict.fromkeys(scored["model_key"]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.6))  # 2 panels per row
    for ax, (metric, title) in zip(axes.flat, PANELS):
        pts, errs = [], [[], []]
        for k in keys:
            g = scored[scored["model_key"] == k]
            a = g[g["question_type"] == "answerable"]
            u = g[g["question_type"] != "answerable"]
            c = a["correct"].fillna(False).astype(bool).to_numpy()
            ans = a["answered"].fillna(False).astype(bool).to_numpy()
            if metric == "exact_match":
                p, lo, hi = mean_ci(c)
            elif metric == "coverage":
                p, lo, hi = mean_ci(ans)
            elif metric == "selective_risk":
                p, lo, hi = ratio_ci(ans & ~c, ans)
            else:
                p, lo, hi = mean_ci(u["answered"].fillna(False).astype(bool).to_numpy()) if len(u) else (float("nan"),) * 3
            pts.append(p * 100)
            errs[0].append(max(0.0, (p - lo) * 100))
            errs[1].append(max(0.0, (hi - p) * 100))
        ax.bar(range(len(keys)), pts, yerr=errs, capsize=4, color="#4C72B0")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(keys, rotation=20, ha="right")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("%")
    fig.tight_layout()
    path = out / "headline.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def training_curves(results_dir: Path) -> Path | None:
    curves = {}
    for name, cfg_path in (("SFT", "configs/sft_config.yaml"), ("DPO", "configs/dpo_config.yaml")):
        ck = last_checkpoint(load_config(cfg_path)["output_dir"])
        if ck:
            curves[name] = json.loads((Path(ck) / "trainer_state.json").read_text())["log_history"]
    if not curves:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, hist in curves.items():
        tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
        ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
        if tr:
            axes[0].plot(*zip(*tr), label=f"{name} train")
        if ev:
            axes[0].plot(*zip(*ev), marker="o", label=f"{name} eval")
        acc = [(h["step"], h["eval_rewards/accuracies"]) for h in hist if "eval_rewards/accuracies" in h]
        if acc:
            axes[1].plot(*zip(*acc), marker="o", label=f"{name} eval reward acc")
    axes[0].set_title("Loss")
    axes[1].set_title("DPO held-out reward accuracy")
    for ax in axes:
        ax.set_xlabel("step")
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = results_dir / "training_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    res = Path(cfg["results_dir"])
    with tracking.stage_run(f"visualize_{args.split}"):
        scores = res / args.split / "scores.csv"
        if scores.exists():
            p = headline(pd.read_csv(scores), res / args.split)
            tracking.log_artifact(p, "figures")
            print(f"→ {p}")
        p2 = training_curves(res)
        if p2:
            tracking.log_artifact(p2, "figures")
            print(f"→ {p2}")


if __name__ == "__main__":
    main()
