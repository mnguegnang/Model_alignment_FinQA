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
  tag_exec_disagreement, runaway_rate, eot_rate, grammar_violation_rate
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.generation import vote
from src.metrics import answers_match, score_response
from src.stats import fmt_ci, mcnemar_exact, mean_ci, paired_diff_ci, ratio_ci


class JoinError(RuntimeError):
    pass


def score_rows(items: dict[str, dict], responses: list[dict], tau: float | None = None) -> pd.DataFrame:
    rows = []
    for r in responses:
        item = items.get(r["uid"])
        if item is None:
            raise JoinError(f"response uid {r['uid']!r} is not in the frozen item set")
        qtype = item["question_type"]
        if qtype == "answerable" and (not item.get("gold_program") or item.get("ground_truth") in (None, "None")):
            raise JoinError(f"answerable item {item['uid']} has no gold program / ground truth")
        table = item["record"]["table"]
        s = score_response(
            r["response"], r["user_prompt"], qtype, item["ground_truth"], item["gold_program"], item["gold_evidence"], table
        )
        s.pop("response_truncated")
        grammar_ok = r.get("grammar_ok")
        if grammar_ok is False and s["answered"]:
            s["answered"] = False  # P1-4 (HF backend): a violating program is not delivered
            s["correct"] = False if qtype == "answerable" else None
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
        }
        if r.get("sc_samples"):
            execs = [
                score_response(t, r["user_prompt"], qtype, None, None, None, table)["executed_answer"] for t in r["sc_samples"]
            ]
            maj, share = vote(execs, lambda a, b: answers_match(a, b))
            row["sc_answer"], row["sc_vote_share"] = maj, share
            row["sc_majority_correct"] = bool(
                maj is not None and qtype == "answerable" and answers_match(str(item["ground_truth"]), maj)
            )
            if tau is not None:
                sc_answered = maj is not None and share >= tau
                row["answered"] = sc_answered
                row["executed_answer"] = maj if sc_answered else None
                row["correct"] = bool(sc_answered and row["sc_majority_correct"]) if qtype == "answerable" else None
        rows.append(row)
    return pd.DataFrame(rows)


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
            row["ungrounded_number_rate"] = fmt_ci(*mean_ci(_b(a["ungrounded_number"])))
            pc = a["program_correct"].dropna()
            row["program_accuracy"] = fmt_ci(*mean_ci(pc.astype(bool))) if len(pc) else "n/a"
            row["tag_answer_exact_match"] = fmt_ci(*mean_ci(_b(a["tag_correct"])))
            dis = a["tag_exec_disagree"].dropna()
            row["tag_exec_disagreement"] = fmt_ci(*mean_ci(dis.astype(bool))) if len(dis) else "n/a"
            for col in ("evidence_precision", "evidence_recall"):
                v = a[col].dropna().astype(float)
                row[col] = fmt_ci(*mean_ci(v)) if len(v) else "n/a"
        if len(u):
            not_answered = ~_b(u["answered"])
            row["refusal_recall"] = fmt_ci(*mean_ci(not_answered))
            row["fabrication_on_unanswerable"] = fmt_ci(*mean_ci(~not_answered))
            for utype, gu in u.groupby("unanswerable_type"):
                row[f"refusal_recall_{utype}"] = fmt_ci(*mean_ci(~_b(gu["answered"])))
        row["runaway_rate"] = fmt_ci(*mean_ci(_b(g["runaway"])))
        if g["stop_reason"].notna().any():
            row["eot_rate"] = fmt_ci(*mean_ci((g["stop_reason"] == "eot").to_numpy()))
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
    """Selective risk and coverage for every threshold τ in the observed shares."""
    rows = []
    for tau in sorted(set(np.round(vote_share, 6)) | {0.0}):
        keep = vote_share >= tau
        cov = float(keep.mean())
        risk = float((keep & ~correct).sum() / keep.sum()) if keep.sum() else float("nan")
        rows.append({"tau": float(tau), "coverage": cov, "selective_risk": risk})
    return pd.DataFrame(rows)


def choose_tau(curve: pd.DataFrame, target_risk: float) -> float | None:
    """Smallest τ (max coverage) whose selective risk ≤ target; None if unreachable."""
    ok = curve[(curve["selective_risk"] <= target_risk) & curve["selective_risk"].notna()]
    return float(ok.sort_values("tau").iloc[0]["tau"]) if len(ok) else None
