"""
Stage 12 (report) — figures for RESULTS_REPORT.md and the README, built only
from artifacts the pipeline already wrote (no GPU, no model calls):

  results/test/summary.csv, paired.csv, scores.csv     (07_exact_match_eval.py)
  logs/dpo.log                                         (03_run_dpo.py trainer logs)
  data/preferences/candidates.jsonl                    (01_build_preference_pairs.py)

Writes results/figures/*.png:
  1_dpo_vs_sft_paired.png        paired differences with 95% CIs (is DPO better?)
  2_refusal_by_type.png          refusal recall per unanswerable type, Wilson 95% CIs
  3_error_anatomy.png            what the SFT model does on the 1,147 answerable test items
  4_dpo_training_signal.png      DPO loss vs ln 2 and held-out reward accuracy vs chance
  5_preference_yield.png         how often the 6 on-policy samples of a prompt agree in outcome
  6_agreement_risk_coverage.png  selective risk vs coverage when abstaining on low agreement

Colours: the first three categorical slots of the dataviz reference palette
(validated all-pairs for colour-vision deficiency); values are direct-labelled
because two of the three sit below 3:1 contrast on white.
"""

from __future__ import annotations

import ast
import collections
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.runtime import chdir_root  # noqa: E402

OUT = Path("results/figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"sft": BLUE, "dpo": ORANGE, "dpo_merged": AQUA}
MODEL_LABEL = {"sft": "SFT", "dpo": "SFT+DPO", "dpo_merged": "SFT+DPO merged"}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "legend.frameon": False,
    }
)


def title(ax, main: str, sub: str) -> None:
    ax.set_title(main, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def parse_ci(cell: str) -> tuple[float, float, float]:
    """'0.1% [-0.3, 0.6]' -> (0.1, -0.3, 0.6)."""
    m = re.match(r"\s*(-?[\d.]+)%\s*\[(-?[\d.]+),\s*(-?[\d.]+)\]", str(cell))
    if not m:
        raise ValueError(f"cannot parse CI cell: {cell!r}")
    return tuple(float(g) for g in m.groups())  # type: ignore[return-value]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval (Brown, Cai & DasGupta 2001, Statistical Science 16(2))."""
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_paired(paired: pd.DataFrame) -> None:
    metrics = [
        ("exact_match_diff", "Exact match"),
        ("selective_risk_diff", "Selective risk"),
        ("fabrication_diff", "Fabrication on unanswerable"),
    ]
    comps = [("dpo - sft", "SFT+DPO − SFT", ORANGE), ("dpo_merged - dpo", "merged − adapter", AQUA)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for mi, (col, _) in enumerate(metrics):
        for ci, (comp, lab, color) in enumerate(comps):
            row = paired[paired["comparison"] == comp]
            if row.empty or pd.isna(row.iloc[0][col]):
                continue
            pt, lo, hi = parse_ci(row.iloc[0][col])
            y = mi + (0.18 if ci == 0 else -0.18)
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(pt, y, "o", ms=8, color=color, mec="white", mew=2, label=lab if mi == 0 else None)
            ax.text(hi + 0.08, y, f"{pt:+.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set_xlabel("Paired difference on the same test items (percentage points, 95% bootstrap CI)")
    ax.set_xlim(-2.2, 3.6)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2, fontsize=9)
    title(ax, "DPO changed nothing measurable", "No difference is significant (McNemar p ≥ 0.25) · n = 1,147 answerable / 300 unanswerable test items")
    fig.savefig(OUT / "1_dpo_vs_sft_paired.png")
    plt.close(fig)


def fig_refusal(scores: pd.DataFrame) -> None:
    u = scores[scores["question_type"] == "unanswerable"]
    types = [("period_swap", "Period swapped"), ("cross_document", "Other filing's context"), ("evidence_deleted", "Evidence deleted")]
    models = ["sft", "dpo", "dpo_merged"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.26
    for mi, m in enumerate(models):
        for ti, (t, _) in enumerate(types):
            g = u[(u["model_key"] == m) & (u["unanswerable_type"] == t)]
            k, n = int(g["refused"].astype(bool).sum()), len(g)
            lo, hi = wilson(k, n)
            y = ti + (mi - 1) * w
            ax.barh(y, k / n * 100, height=w - 0.04, color=MODEL_COLOR[m], label=MODEL_LABEL[m] if ti == 0 else None)
            ax.plot([lo * 100, hi * 100], [y, y], color=INK, lw=1)
            ax.text(103, y, f"{k}/{n}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(types)), [t[1] for t in types])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Refusal recall on unanswerable test items (%, Wilson 95% CI)")
    ax.legend(loc="lower left", fontsize=9, ncols=3, bbox_to_anchor=(0, -0.42))
    title(ax, "One in three 'evidence deleted' questions still gets an answer", "Refusal is near-perfect when the period or the filing is wrong")
    fig.savefig(OUT / "2_refusal_by_type.png")
    plt.close(fig)


def fig_anatomy(scores: pd.DataFrame) -> None:
    a = scores[(scores["model_key"] == "sft") & (scores["question_type"] == "answerable")].copy()
    for c in ("answered", "correct", "refused"):
        a[c] = a[c].astype(bool)
    ops = lambda p: re.findall(r"([a-z_]+)\(", str(p))  # noqa: E731
    cats: collections.Counter = collections.Counter()
    for _, r in a.iterrows():
        if r["refused"]:
            cats["Refused (false refusal)"] += 1
        elif not r["answered"]:
            cats["No executable program"] += 1
        elif r["correct"]:
            cats["Correct"] += 1
        else:
            go, po = ops(r["gold_program"]), ops(r["program"])
            try:  # yes/no answers (greater/equal programs) have no numeric value
                g, e = float(r["ground_truth"]), float(r["executed_answer"])
            except (TypeError, ValueError):
                g = e = 0.0
            if len(go) != len(po):
                cats["Wrong: missing / extra step"] += 1
            elif go != po:
                cats["Wrong: wrong operation"] += 1
            elif g and abs(e + g) <= 1e-6 * max(1, abs(g)):
                cats["Wrong: operands swapped (sign)"] += 1
            else:
                cats["Wrong: wrong number picked"] += 1
    order = [
        "Correct",
        "Wrong: missing / extra step",
        "Wrong: wrong number picked",
        "Wrong: wrong operation",
        "Wrong: operands swapped (sign)",
        "Refused (false refusal)",
        "No executable program",
    ]
    vals = [cats.get(k, 0) for k in order]
    n = sum(vals)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = [BLUE] + [ORANGE] * 4 + [INK2] * 2
    ax.barh(range(len(order)), vals, color=colors, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 8, i, f"{v}  ({v / n:.1%})", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel(f"SFT model, answerable test items (n = {n})")
    title(ax, "Errors are well-formed, grounded and wrong", "0 of 266 wrong answers cite a number absent from the context: the program, not the numbers, is wrong")
    fig.savefig(OUT / "3_error_anatomy.png")
    plt.close(fig)


def fig_dpo_training(log_text: str) -> None:
    tr = [ast.literal_eval(m) for m in re.findall(r"\{'loss': [^}]*\}", log_text)]
    ev = [ast.literal_eval(m) for m in re.findall(r"\{'eval_loss'[^}]*\}", log_text)]
    if not tr:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    ep = [float(t["epoch"]) for t in tr]
    a1.plot(ep, [float(t["loss"]) for t in tr], "-o", color=ORANGE, lw=2, ms=6, mec="white", mew=1.5, label="train")
    if ev:
        a1.plot([float(e["epoch"]) for e in ev], [float(e["eval_loss"]) for e in ev], "-s", color=BLUE, lw=2, ms=6, mec="white", mew=1.5, label="held-out")
    a1.axhline(math.log(2), color=INK, lw=1, ls="--")
    a1.text(0.98, math.log(2) + 0.0004, "ln 2 = unchanged policy", ha="right", fontsize=8, color=INK2, transform=a1.get_yaxis_transform())
    a1.set_xlabel("Epoch")
    a1.set_ylabel("DPO loss")
    a1.set_ylim(0.684, 0.696)
    a1.legend(fontsize=8.5, loc="lower left")
    a1.set_title("Loss barely leaves ln 2", loc="left", fontsize=10.5, fontweight="bold")
    a2.plot(ep, [float(t["rewards/accuracies"]) * 100 for t in tr], "-o", color=ORANGE, lw=2, ms=6, mec="white", mew=1.5, label="train")
    if ev:
        a2.plot([float(e["epoch"]) for e in ev], [float(e["eval_rewards/accuracies"]) * 100 for e in ev], "-s", color=BLUE, lw=2, ms=6, mec="white", mew=1.5, label="held-out")
    a2.axhline(50, color=INK, lw=1, ls="--")
    a2.text(0.02, 50.8, "chance", fontsize=8, color=INK2, transform=a2.get_yaxis_transform())
    last = tr[-1]
    a2.text(0.98, 0.06, f"final reward margin {float(last['rewards/margins']):.3f}", transform=a2.transAxes, ha="right", fontsize=8, color=INK2)
    a2.set_xlabel("Epoch")
    a2.set_ylabel("Reward accuracy (%)")
    a2.set_ylim(30, 70)
    a2.set_title("Preferred answer ranked first ~60%", loc="left", fontsize=10.5, fontweight="bold")
    fig.suptitle("DPO training signal: 26 optimizer steps, implicit rewards ≈ 0", x=0.02, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(OUT / "4_dpo_training_signal.png")
    plt.close(fig)


def load_candidates() -> list[dict]:
    with open("data/preferences/candidates.jsonl") as f:
        return [json.loads(line) for line in f]


def fig_yield(cands: list[dict]) -> None:
    groups: collections.Counter = collections.Counter()
    for x in cands:
        labels = {k["label"] for k in x["candidates"]}
        kind = "Answerable" if x["question_type"] == "answerable" else "Unanswerable"
        if len(labels) > 1:
            groups[(kind, "Mixed outcomes")] += 1
        else:
            groups[(kind, f"All 6 {labels.pop()}")] += 1
    rows = sorted(groups.items(), key=lambda kv: (kv[0][0], -kv[1]))
    labels = [f"{k[0]}: {k[1]}" for k, _ in rows]
    vals = [v for _, v in rows]
    colors = [ORANGE if "Mixed" in lab else BLUE if "correct" in lab or "refused" in lab else INK2 for lab in labels]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.barh(range(len(vals)), vals, color=colors, height=0.62)
    total = len(cands)
    for i, v in enumerate(vals):
        ax.text(v + 12, i, f"{v}  ({v / total:.0%})", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel(f"Training prompts, 6 SFT samples each at T = 0.8 (n = {total})")
    title(ax, "Six samples mostly agree: 61% of answerable prompts are all correct", "Only mixed prompts contain an on-policy correct and wrong answer; other pairs use gold targets or template refusals")
    fig.savefig(OUT / "5_preference_yield.png")
    plt.close(fig)


def fig_agreement(cands: list[dict]) -> dict:
    def prog(t: str) -> str:
        if "cannot answer" in t.lower():
            return "REFUSE"
        m = re.search(r"Reasoning Steps:\s*(.*)", t)
        return m.group(1).strip() if m else t.strip()

    share, ok = [], []
    for x in cands:
        if x["question_type"] != "answerable":
            continue
        progs = [prog(k["text"]) for k in x["candidates"]]
        mode, cnt = collections.Counter(progs).most_common(1)[0]
        if mode == "REFUSE":
            continue
        share.append(cnt / len(progs))
        ok.append(x["candidates"][progs.index(mode)]["label"] == "correct")
    share, ok = np.array(share), np.array(ok)
    pts = []
    for tau in sorted(set(share)):
        m = share >= tau
        pts.append((tau, m.mean() * 100, (1 - ok[m].mean()) * 100))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot([p[1] for p in pts], [p[2] for p in pts], "-o", color=BLUE, lw=2, ms=8, mec="white", mew=2)
    for tau, cov, risk in pts:
        k = round(tau * 6)
        ax.annotate(f"≥{k}/6 agree", (cov, risk), textcoords="offset points", xytext=(6, 6), fontsize=8, color=INK2)
    ax.set_xlabel("Coverage: share of questions answered (%)")
    ax.set_ylabel("Selective risk: wrong among answered (%)")
    ax.set_xlim(50, 103)
    ax.set_ylim(0, 17)
    ax.invert_xaxis()
    title(
        ax,
        "Answer only when samples agree: error rate falls from 15% to 5%",
        f"Majority program of 6 SFT samples, {len(ok):,} answerable FinQA train prompts (seen in SFT: optimistic)",
    )
    fig.savefig(OUT / "6_agreement_risk_coverage.png")
    plt.close(fig)
    from sklearn.metrics import roc_auc_score

    return {"n": int(len(ok)), "auroc": float(roc_auc_score(ok, share)), "points": pts}


def main() -> None:
    chdir_root()
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv("results/test/scores.csv")
    paired = pd.read_csv("results/test/paired.csv")
    fig_paired(paired)
    fig_refusal(scores)
    fig_anatomy(scores)
    if Path("logs/dpo.log").exists():
        fig_dpo_training(Path("logs/dpo.log").read_text())
    cands = load_candidates()
    fig_yield(cands)
    info = fig_agreement(cands)
    print(f"agreement signal: n={info['n']} AUROC={info['auroc']:.3f}")
    for p in sorted(OUT.glob("*.png")):
        print("→", p)


if __name__ == "__main__":
    main()
