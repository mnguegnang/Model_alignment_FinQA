import json
import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import JoinError, choose_tau, paired_comparisons, risk_coverage, score_rows, summarize
from src.stats import auroc, mcnemar_exact, mean_ci, ratio_ci


def test_mcnemar_exact_values():
    r = mcnemar_exact([True] * 10 + [False] * 10, [True] * 10 + [True] * 8 + [False] * 2)
    assert (r["b01"], r["b10"]) == (8, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5**8)
    assert mcnemar_exact([True, False], [True, False])["p_value"] == 1.0


def test_cis_cover_point():
    p, lo, hi = mean_ci([1, 0, 1, 1, 0] * 40)
    assert lo <= p <= hi and p == pytest.approx(0.6)
    p, lo, hi = ratio_ci([1, 0, 0, 1] * 25, [1, 1, 0, 1] * 25)
    assert p == pytest.approx(2 / 3) and lo <= p <= hi


def test_auroc():
    assert auroc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5
    assert math.isnan(auroc([0.1], [True]))


def test_risk_coverage_and_tau():
    share = np.array([1.0, 1.0, 0.8, 0.6, 0.4, 0.2])
    correct = np.array([True, True, True, False, False, False])
    curve = risk_coverage(share, correct)
    assert choose_tau(curve, 0.0) == pytest.approx(0.8)
    assert choose_tau(curve, -1.0) is None


def _item(uid, qtype="answerable", utype=None):
    table = [["", "a"], ["r", "5829"], ["s", "5735"]]
    return {
        "uid": uid,
        "id": uid,
        "question_type": qtype,
        "unanswerable_type": utype,
        "ground_truth": None if utype else "94.0",
        "gold_program": None if utype else "subtract(5829, 5735)",
        "gold_evidence": [] if utype else ["table_1", "table_2"],
        "record": {"table": table},
    }


PROMPT = "[table_1] r | 5829\n[table_2] s | 5735"
GOOD = "<thought>\nEvidence: table_1, table_2\nReasoning Steps: subtract(5829, 5735)\n</thought>"
BAD = "<thought>\nEvidence: table_1\nReasoning Steps: add(5829, 5735)\n</thought>"
REF = "<thought>\nEvidence: none\nReasoning Steps: none\n</thought>\n<answer>\nI cannot answer this based on the provided text.\n</answer>"


def _resp(uid, key, text, **kw):
    return {"uid": uid, "model_key": key, "model_name": key, "user_prompt": PROMPT, "response": text, "stop_reason": "eot", **kw}


def _fixture():
    items = {f"a{i}": _item(f"a{i}") for i in range(20)}
    items.update({f"u{i}": _item(f"u{i}", "unanswerable", "period_swap") for i in range(10)})
    resp = []
    for i in range(20):
        resp.append(_resp(f"a{i}", "sft", GOOD if i < 10 else BAD))
        resp.append(_resp(f"a{i}", "dpo", GOOD if i < 14 else REF))
    for i in range(10):
        resp.append(_resp(f"u{i}", "sft", GOOD))
        resp.append(_resp(f"u{i}", "dpo", REF))
    return items, resp


def test_join_on_uid_with_shuffled_order(test_split):
    """P0-1 acceptance: rows built from a SHUFFLED sample join to the FinQA record with the same id."""
    import random

    from src.runtime import make_item

    sample = random.Random(3).sample(test_split, 50)
    items = {it["uid"]: it for it in (make_item(r, "test", "answerable") for r in sample)}
    by_id = {r["id"]: r for r in test_split}
    responses = [_resp(uid, "m", "x") for uid in reversed(list(items))]
    scored = score_rows(items, [dict(r, user_prompt="") for r in responses])
    for _, row in scored.iterrows():
        assert row["gold_program"] == by_id[row["id"]]["qa"]["program"]
        assert row["ground_truth"] == str(by_id[row["id"]]["qa"]["exe_ans"])


def test_join_fails_loudly():
    items, resp = _fixture()
    with pytest.raises(JoinError):
        score_rows(items, resp + [_resp("missing", "sft", GOOD)])
    bad = dict(items)
    bad["a0"] = dict(bad["a0"], gold_program=None)
    with pytest.raises(JoinError):
        score_rows(bad, resp)


def test_summary_reports_named_rates_and_paired():
    items, resp = _fixture()
    scored = score_rows(items, resp)
    s = summarize(scored).set_index("model_key")
    for col in (
        "exact_match",
        "coverage",
        "selective_risk",
        "wrong_answer_rate",
        "false_refusal_rate",
        "ungrounded_number_rate",
        "fabrication_on_unanswerable",
        "refusal_recall",
        "refusal_recall_period_swap",
        "evidence_precision",
        "evidence_recall",
        "program_accuracy",
        "eot_rate",
    ):
        assert col in s.columns, col
    assert s.loc["sft", "exact_match"].startswith("50.0%") and s.loc["sft", "selective_risk"].startswith("50.0%")
    assert s.loc["dpo", "selective_risk"].startswith("0.0%") and s.loc["dpo", "coverage"].startswith("70.0%")
    assert s.loc["sft", "fabrication_on_unanswerable"].startswith("100.0%")
    p = paired_comparisons(scored, [("sft", "dpo")]).iloc[0]
    assert p["b01_A_wrong_B_right"] == 4 and p["b10_A_right_B_wrong"] == 0
    assert p["selective_risk_diff_excludes_zero"]


def test_grammar_violation_and_self_consistency_tau():
    items, _ = _fixture()
    r = [_resp("a0", "m", GOOD, grammar_ok=False), _resp("a1", "m", GOOD, sc_samples=[GOOD, GOOD, BAD, BAD, BAD])]
    scored = score_rows({k: items[k] for k in ("a0", "a1")}, r, tau=0.6).set_index("uid")
    assert not scored.loc["a0", "answered"]
    assert scored.loc["a1", "sc_vote_share"] == pytest.approx(0.6) and not scored.loc["a1", "sc_majority_correct"]
    assert scored.loc["a1", "answered"] and not scored.loc["a1", "correct"]


def test_gate_check():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("gate", Path(__file__).parents[1] / "scripts" / "gate_check.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    df = pd.DataFrame(
        {
            "question_type": ["answerable"] * 100,
            "stop_reason": ["eot"] * 100,
            "runaway": [False] * 100,
            "refused": [False] * 98 + [True] * 2,
        }
    )
    ok, info = gate.evaluate_gate(df, 0.99, 0.01, 0.03, 100)
    assert ok, json.dumps(info)
    df.loc[0:5, "stop_reason"] = "length"
    assert not gate.evaluate_gate(df, 0.99, 0.01, 0.03, 100)[0]
