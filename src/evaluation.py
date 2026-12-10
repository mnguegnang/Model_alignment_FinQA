"""
Deterministic scoring and summary of model responses (07 and 11 use this).

Join (P0-1): responses join the frozen items on `uid`, never on row position.
An answerable item without a gold program or ground truth raises.

Answer (P1-1): the executor's result for the model's own program. The model's
<answer> tag is a diagnostic; a non-executable program, a grammar violation
(P1-4, HF backend) or a below-τ self-consistency vote (P1-5) is an abstention.

Rates per model (P0-3), each with a 95% bootstrap CI:
  exact_match             correct / answerable (abstentions count as not correct)
  coverage                answered / answerable
  selective_risk          wrong / answered  ← headline, reported with coverage
  wrong_answer_rate       answered & wrong / answerable
  false_refusal_rate      explicit refusals / answerable
  ungrounded_number_rate  responses citing a number absent from the prompt
  fabrication_on_unanswerable  answered / unanswerable  (= 1 − refusal_recall)
  refusal_recall[_<type>] not answered / unanswerable, overall and per type
  evidence_precision / evidence_recall, program_accuracy, tag_answer_exact_match,
  tag_exec_disagreement, runaway_rate, eot_rate, clean_stop_rate, grammar_violation_rate

Outcome per row (H3): answered | refused (the model's answer is the refusal
sentence) | abstained (the system withheld an answer: grammar violation, vote
share below τ, a consistency rule) | format_failure (no refusal and no
executable program). refusal_recall counts explicit refusals only;
format_failure_rate and abstention_rate are reported beside it.

Confidence-target score (H2, Kalai et al. 2025 §4.2), answerable items:
+1 correct, 0 not answered, −t/(1−t) answered wrong; t = 0.5, 0.75, 0.9.
AURC (H2) and the majority-vote exact match are reported when
self-consistency samples exist.

Selective variant (H1/H5): when τ is set (with samples) or consistency rules
are adopted, score_rows adds rows with model_key '<key>+abstain' — the same
items answered by the majority vote (if samples exist) and withheld below τ or
when an adopted rule fires. The greedy rows stay unchanged, and paired.csv
compares '<key>' with '<key>+abstain'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.generation import vote
from src.metrics import answers_match, consistency_flags, score_response
from src.stats import bootstrap_stat, fmt_ci, mcnemar_exact, mean_ci, paired_diff_ci, ratio_ci


class JoinError(RuntimeError):
    pass


ABSTAIN_SUFFIX = "+abstain"
CT_THRESHOLDS = (0.5, 0.75, 0.9)


def _outcome(answered: bool, refused: bool, abstain_reason: str | None) -> str:
    if answered:
        return "answered"
    if refused:
        return "refused"
    return "abstained" if abstain_reason else "format_failure"


def score_rows(
    items: dict[str, dict],
    responses: list[dict],
    tau: float | None = None,
    checks: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    checks = tuple(checks or ())
    rows = []
    for r in responses:
        item = items.get(r["uid"])
        if item is None:
            raise JoinError(f"response uid {r['uid']!r} is not in the frozen item set")
        qtype = item["question_type"]
        if qtype == "answerable" and (not item.get("gold_program") or item.get("ground_truth") in (None, "None")):
            raise JoinError(f"answerable item {item['uid']} has no gold program / ground truth")
        table = item["record"]["table"]
        question = (item["record"].get("qa") or {}).get("question")
        s = score_response(
            r["response"], r["user_prompt"], qtype, item["ground_truth"], item["gold_program"], item["gold_evidence"], table
        )
        s.pop("response_truncated")
        grammar_ok = r.get("grammar_ok")
        abstain_reason = None
        if grammar_ok is False and s["answered"]:
            s["answered"] = False  # P1-4 (HF backend): a violating program is not delivered
            s["correct"] = False if qtype == "answerable" else None
            abstain_reason = "grammar"
        flags = consistency_flags(r["response"], r["user_prompt"], question)
        row = {
            "uid": r["uid"],
            "model_key": r["model_key"],
            "model_name": r["model_name"],
            "precision": r.get("precision"),
            "prompt_version": r.get("prompt_version"),
            "question_type": qtype,
            "unanswerable_type": item.get("unanswerable_type"),
            "id": item["id"],
            "ground_truth": item["ground_truth"],
            "gold_program": item["gold_program"],
            "stop_reason": r.get("stop_reason"),
            "grammar_ok": grammar_ok,
            **s,
            "abstain_reason": abstain_reason,
            "outcome": _outcome(s["answered"], s["refused"], abstain_reason),
            **{f"flag_{k}": v for k, v in flags.items()},
        }
        sc_flags = None
        if r.get("sc_samples"):
            execs = [
                score_response(t, r["user_prompt"], qtype, None, None, None, table)["executed_answer"] for t in r["sc_samples"]
            ]
            maj, share = vote(execs, lambda a, b: answers_match(a, b))
            row["sc_answer"], row["sc_vote_share"] = maj, share
            row["sc_majority_correct"] = bool(
                maj is not None and qtype == "answerable" and answers_match(str(item["ground_truth"]), maj)
            )
            if maj is not None:  # flags of the first sample that voted for the majority
                rep = next(t for t, e in zip(r["sc_samples"], execs) if e is not None and answers_match(maj, e))
                sc_flags = consistency_flags(rep, r["user_prompt"], question)
        rows.append(row)

        use_sc = tau is not None and r.get("sc_samples")
        if use_sc or checks:
            sel = dict(row, model_key=row["model_key"] + ABSTAIN_SUFFIX, model_name=row["model_name"] + " + abstention")
            if use_sc:
                answered = row["sc_answer"] is not None and row["sc_vote_share"] >= tau
                executed = row["sc_answer"] if answered else None
                reason = None if answered else "sc_vote"
                fl = sc_flags or flags
            else:
                answered, executed, reason, fl = row["answered"], row["executed_answer"], abstain_reason, flags
            fired = [c for c in checks if fl.get(c)]
            if answered and fired:
                answered, executed, reason = False, None, "consistency:" + "+".join(fired)
            sel["answered"], sel["executed_answer"], sel["abstain_reason"] = answered, executed, reason
            sel["correct"] = (
                bool(answered and answers_match(str(item["ground_truth"]), executed)) if qtype == "answerable" else None
            )
            sel["ungrounded_number"] = bool(row["ungrounded_number"] and answered and not use_sc)
            sel["outcome"] = _outcome(answered, row["refused"], reason)
            rows.append(sel)
    return pd.DataFrame(rows)


def ct_scores(correct: np.ndarray, answered: np.ndarray, t: float) -> np.ndarray:
    """Per-item confidence-target score (Kalai et al. 2025, §4.2)."""
    return np.where(correct, 1.0, np.where(answered, -t / (1 - t), 0.0))


def aurc(confidence: np.ndarray, correct: np.ndarray) -> float:
    """Area under the risk–coverage curve: mean selective risk over the
    coverages 1/n … n/n when items are answered in order of confidence."""
    n = len(confidence)
    if n == 0:
        return float("nan")
    order = np.argsort(-np.asarray(confidence, dtype=float), kind="stable")
    err = ~np.asarray(correct, dtype=bool)[order]
    return float((np.cumsum(err) / np.arange(1, n + 1)).mean())


def _b(series: pd.Series) -> np.ndarray:
    return series.map(lambda v: bool(v) if v is not None and v == v else False).to_numpy(dtype=bool)


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in scored.groupby("model_key", sort=False):
        a = g[g["question_type"] == "answerable"]
        u = g[g["question_type"] != "answerable"]
        row: dict = {
            "model_key": key,
            "model_name": g["model_name"].iloc[0],
            "precision": g["precision"].iloc[0],
            "n_answerable": len(a),
            "n_unanswerable": len(u),
        }
        if len(a):
            correct, answered = _b(a["correct"]), _b(a["answered"])
            wrong_answered = answered & ~correct
            row["exact_match"] = fmt_ci(*mean_ci(correct))
            row["coverage"] = fmt_ci(*mean_ci(answered))
            row["selective_risk"] = fmt_ci(*ratio_ci(wrong_answered, answered))
            row["wrong_answer_rate"] = fmt_ci(*mean_ci(wrong_answered))
            row["false_refusal_rate"] = fmt_ci(*mean_ci(_b(a["refused"])))
            row["false_refusal_rate_point"] = float(_b(a["refused"]).mean())
            # among delivered answers only: a withheld program is not a hallucination (§5 issue 3)
            row["ungrounded_number_rate"] = fmt_ci(*mean_ci(_b(a["ungrounded_number"]) & answered))
            row["abstention_rate"] = fmt_ci(*mean_ci((a["outcome"] == "abstained").to_numpy()))
            for t in CT_THRESHOLDS:
                row[f"ct_score_t{int(t * 100)}"] = fmt_ci(*mean_ci(ct_scores(correct, answered, t)), pct=False)
            pc = a["program_correct"].dropna()
            row["program_accuracy"] = fmt_ci(*mean_ci(pc.astype(bool))) if len(pc) else "n/a"
            row["tag_answer_exact_match"] = fmt_ci(*mean_ci(_b(a["tag_correct"])))
            dis = a["tag_exec_disagree"].dropna()
            row["tag_exec_disagreement"] = fmt_ci(*mean_ci(dis.astype(bool))) if len(dis) else "n/a"
            for col in ("evidence_precision", "evidence_recall"):
                v = a[col].dropna().astype(float)
                row[col] = fmt_ci(*mean_ci(v)) if len(v) else "n/a"
            if "sc_vote_share" in a and a["sc_vote_share"].notna().all():
                share = a["sc_vote_share"].to_numpy(dtype=float)
                maj_ok = _b(a["sc_majority_correct"])
                row["sc_majority_exact_match"] = fmt_ci(*mean_ci(maj_ok))
                row["aurc"] = fmt_ci(*bootstrap_stat(len(share), lambda i: aurc(share[i], maj_ok[i])))
        if len(u):
            answered_u = _b(u["answered"])
            row["refusal_recall"] = fmt_ci(*mean_ci((u["outcome"] == "refused").to_numpy()))
            row["fabrication_on_unanswerable"] = fmt_ci(*mean_ci(answered_u))
            row["abstention_on_unanswerable"] = fmt_ci(*mean_ci((u["outcome"] == "abstained").to_numpy()))
            for utype, gu in u.groupby("unanswerable_type"):
                row[f"refusal_recall_{utype}"] = fmt_ci(*mean_ci((gu["outcome"] == "refused").to_numpy()))
        row["format_failure_rate"] = fmt_ci(*mean_ci((g["outcome"] == "format_failure").to_numpy()))
        row["runaway_rate"] = fmt_ci(*mean_ci(_b(g["runaway"])))
        if g["stop_reason"].notna().any():
            row["eot_rate"] = fmt_ci(*mean_ci((g["stop_reason"] == "eot").to_numpy()))
            # the gate's measure (scripts/gate_check.py): the </answer> stop string is a clean end
            row["clean_stop_rate"] = fmt_ci(*mean_ci(g["stop_reason"].isin(("eot", "stop_string")).to_numpy()))
        if g["grammar_ok"].notna().any():
            gv = g["grammar_ok"].dropna()
            row["grammar_violation_rate"] = fmt_ci(*mean_ci(~gv.astype(bool).to_numpy()))
        out.append(row)
    return pd.DataFrame(out)


def paired_comparisons(scored: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """B − A on the same items: exact match (McNemar + bootstrap), selective
    risk (paired bootstrap of the ratio), fabrication on unanswerable."""
    rows = []
    for a_key, b_key in pairs:
        A = scored[scored["model_key"] == a_key].set_index("uid")
        B = scored[scored["model_key"] == b_key].set_index("uid")
        common = A.index.intersection(B.index)
        if len(common) == 0:
            continue
        A, B = A.loc[common], B.loc[common]
        ans = (A["question_type"] == "answerable").to_numpy()
        a_c, b_c = _b(A["correct"])[ans], _b(B["correct"])[ans]
        a_ans, b_ans = _b(A["answered"])[ans], _b(B["answered"])[ans]
        n = int(ans.sum())

        def risk(c, d):
            return lambda idx: (float((d[idx] & ~c[idx]).sum() / d[idx].sum()) if d[idx].sum() else float("nan"))

        em = paired_diff_ci(lambda i: float(a_c[i].mean()), lambda i: float(b_c[i].mean()), n)
        cov = paired_diff_ci(lambda i: float(a_ans[i].mean()), lambda i: float(b_ans[i].mean()), n)
        a_ct, b_ct = ct_scores(a_c, a_ans, 0.75), ct_scores(b_c, b_ans, 0.75)
        ct = paired_diff_ci(lambda i: float(a_ct[i].mean()), lambda i: float(b_ct[i].mean()), n)
        sr = paired_diff_ci(risk(a_c, a_ans), risk(b_c, b_ans), n)
        mc = mcnemar_exact(a_c, b_c)
        row = {
            "comparison": f"{b_key} - {a_key}",
            "n_answerable": n,
            "exact_match_diff": fmt_ci(*em),
            "exact_match_mcnemar_p": round(mc["p_value"], 5),
            "b01_A_wrong_B_right": mc["b01"],
            "b10_A_right_B_wrong": mc["b10"],
            "selective_risk_diff": fmt_ci(*sr),
            "selective_risk_diff_excludes_zero": bool(sr[1] > 0 or sr[2] < 0),
            "coverage_diff": fmt_ci(*cov),
            "ct_score_t75_diff": fmt_ci(*ct, pct=False),
            "ct_score_t75_diff_excludes_zero": bool(ct[1] > 0 or ct[2] < 0),
        }
        un = ~ans
        if un.any():
            fa, fb = _b(A["answered"])[un], _b(B["answered"])[un]
            fd = paired_diff_ci(lambda i: float(fa[i].mean()), lambda i: float(fb[i].mean()), int(un.sum()))
            row["fabrication_diff"] = fmt_ci(*fd)
            row["fabrication_mcnemar_p"] = round(mcnemar_exact(~fa, ~fb)["p_value"], 5)
        rows.append(row)
    return pd.DataFrame(rows)


def risk_coverage(vote_share: np.ndarray, correct: np.ndarray) -> pd.DataFrame:
    """Selective risk and coverage for every threshold τ in the observed shares.
    A share of 0 (no sample executed) is never an answer, whatever τ."""
    rows = []
    for tau in sorted(set(np.round(vote_share, 6)) | {0.0}):
        keep = (vote_share >= tau) & (vote_share > 0)
        cov = float(keep.mean())
        risk = float((keep & ~correct).sum() / keep.sum()) if keep.sum() else float("nan")
        rows.append({"tau": float(tau), "coverage": cov, "selective_risk": risk})
    return pd.DataFrame(rows)


def choose_tau(curve: pd.DataFrame, target_risk: float) -> float | None:
    """Smallest τ (max coverage) whose selective risk ≤ target; None if unreachable."""
    ok = curve[(curve["selective_risk"] <= target_risk) & curve["selective_risk"].notna()]
    return float(ok.sort_values("tau").iloc[0]["tau"]) if len(ok) else None


def choose_tau_with_floor(curve: pd.DataFrame, min_coverage: float, target_risk: float | None = None) -> float | None:
    """H1: the τ with the lowest selective risk among those keeping coverage ≥
    `min_coverage` (fixed in advance); ties → higher coverage. With
    `target_risk`, only τ at or below that risk qualify. None if none qualifies."""
    ok = curve[(curve["coverage"] >= min_coverage) & curve["selective_risk"].notna()]
    if target_risk is not None:
        ok = ok[ok["selective_risk"] <= target_risk]
    if not len(ok):
        return None
    return float(ok.sort_values(["selective_risk", "coverage"], ascending=[True, False]).iloc[0]["tau"])


def load_responses(results_dir, split: str, key: str) -> list[dict]:
    """Responses of one model, with self-consistency samples merged in from the
    sidecar <key>.sc.jsonl that 05_generate_responses.py writes (P1-5/H1)."""
    from pathlib import Path

    from src.resume import JsonlStore
    from src.runtime import read_jsonl

    base = Path(results_dir) / "responses" / split
    p = base / f"{key}.jsonl"
    if not p.exists():
        return []
    rows = read_jsonl(p)
    sc = base / f"{key}.sc.jsonl"
    if sc.exists():
        samples = {r["uid"]: r["sc_samples"] for r in JsonlStore(sc, key_field="uid").records()}
        for r in rows:
            if r["uid"] in samples:
                r["sc_samples"] = samples[r["uid"]]
    return rows
