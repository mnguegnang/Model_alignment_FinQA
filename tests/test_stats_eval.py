import json
import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    JoinError,
    aurc,
    choose_tau,
    choose_tau_with_floor,
    ct_scores,
    load_responses,
    paired_comparisons,
    risk_coverage,
    score_rows,
    summarize,
)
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


def test_tau_with_coverage_floor():
    """H1: the old target-risk rule passes everything when risk is already low;
    the floor rule picks the lowest risk that keeps coverage ≥ the floor."""
    share = np.array([1.0] * 6 + [0.5] * 3 + [0.0])
    correct = np.array([True] * 6 + [False] * 3 + [False])
    curve = risk_coverage(share, correct)
    assert curve.loc[curve["tau"] == 0.0, "coverage"].iloc[0] == pytest.approx(0.9)  # share 0 is never an answer
    assert choose_tau(curve, 0.5) == 0.0  # old rule: no abstention at all
    assert choose_tau_with_floor(curve, 0.6) == pytest.approx(1.0)
    assert choose_tau_with_floor(curve, 0.8) == pytest.approx(0.0)
    assert choose_tau_with_floor(curve, 0.95) is None


def test_ct_score_and_aurc():
    correct = np.array([True, False, False])
    answered = np.array([True, True, False])
    assert ct_scores(correct, answered, 0.75).tolist() == [1.0, -3.0, 0.0]
    assert aurc(np.array([0.9, 0.8, 0.1]), np.array([True, True, False])) == pytest.approx((0 + 0 + 1 / 3) / 3)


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
        "clean_stop_rate",
        "format_failure_rate",
        "abstention_rate",
        "ct_score_t50",
        "ct_score_t75",
        "ct_score_t90",
    ):
        assert col in s.columns, col
    assert s.loc["sft", "ct_score_t75"].startswith("-1.000")  # 10 right (+1), 10 wrong (−3) over 20
    assert s.loc["sft", "exact_match"].startswith("50.0%") and s.loc["sft", "selective_risk"].startswith("50.0%")
    assert s.loc["dpo", "selective_risk"].startswith("0.0%") and s.loc["dpo", "coverage"].startswith("70.0%")
    assert s.loc["sft", "fabrication_on_unanswerable"].startswith("100.0%")
    p = paired_comparisons(scored, [("sft", "dpo")]).iloc[0]
    assert p["b01_A_wrong_B_right"] == 4 and p["b10_A_right_B_wrong"] == 0
    assert p["selective_risk_diff_excludes_zero"]
    assert p["ct_score_t75_diff"].startswith("1.700")  # dpo 14/20 = 0.70 vs sft −1.00 and p["ct_score_t75_diff_excludes_zero"]


def test_grammar_violation_and_self_consistency_tau():
    items, _ = _fixture()
    r = [_resp("a0", "m", GOOD, grammar_ok=False), _resp("a1", "m", GOOD, sc_samples=[GOOD, GOOD, BAD, BAD, BAD])]
    scored = score_rows({k: items[k] for k in ("a0", "a1")}, r, tau=0.6)
    greedy = scored[scored["model_key"] == "m"].set_index("uid")
    sel = scored[scored["model_key"] == "m+abstain"].set_index("uid")
    assert not greedy.loc["a0", "answered"] and greedy.loc["a0", "outcome"] == "abstained"
    assert greedy.loc["a1", "answered"] and greedy.loc["a1", "correct"]  # greedy rows are never overridden
    assert sel.loc["a1", "sc_vote_share"] == pytest.approx(0.6) and not sel.loc["a1", "sc_majority_correct"]
    assert sel.loc["a1", "answered"] and not sel.loc["a1", "correct"]
    sel = score_rows({"a1": items["a1"]}, r[1:], tau=0.8).set_index("model_key").loc["m+abstain"]
    assert not sel["answered"] and sel["outcome"] == "abstained" and sel["abstain_reason"] == "sc_vote"


def test_outcomes_separate_refusal_from_format_failure():
    """H3: an echo of the prompt is a format failure, not a refusal."""
    items, _ = _fixture()
    echo = 'Question: …\nIf the context does not contain the information needed, answer exactly: "I cannot answer this based on the provided text."'
    r = [_resp(f"u{i}", "base", echo) for i in range(5)] + [_resp(f"u{i}", "sft", REF) for i in range(5)]
    scored = score_rows({f"u{i}": items[f"u{i}"] for i in range(5)}, r)
    s = summarize(scored).set_index("model_key")
    assert s.loc["base", "refusal_recall"].startswith("0.0%") and s.loc["base", "format_failure_rate"].startswith("100.0%")
    assert s.loc["base", "fabrication_on_unanswerable"].startswith("0.0%")
    assert s.loc["sft", "refusal_recall"].startswith("100.0%") and s.loc["sft", "format_failure_rate"].startswith("0.0%")


def test_consistency_rule_abstains_in_variant_only():
    """H5: an adopted rule withholds a flagged answer in '<key>+abstain' only."""
    items, _ = _fixture()
    uncited = "<thought>\nEvidence: table_1\nReasoning Steps: subtract(5829, 5735)\n</thought>"
    r = [_resp("a0", "m", uncited), _resp("a1", "m", GOOD)]
    scored = score_rows({k: items[k] for k in ("a0", "a1")}, r, checks=["uncited_operand"])
    g = scored.set_index(["model_key", "uid"])
    assert g.loc[("m", "a0"), "flag_uncited_operand"] and not g.loc[("m", "a1"), "flag_uncited_operand"]
    assert g.loc[("m", "a0"), "correct"] and not g.loc[("m+abstain", "a0"), "answered"]
    assert g.loc[("m+abstain", "a0"), "abstain_reason"] == "consistency:uncited_operand"
    assert g.loc[("m+abstain", "a1"), "correct"]
    assert len(score_rows({k: items[k] for k in ("a0", "a1")}, r)) == 2  # no rules, no τ → no variant


def test_load_responses_merges_sidecar(tmp_path):
    d = tmp_path / "responses" / "dev"
    d.mkdir(parents=True)
    (d / "sft.jsonl").write_text(json.dumps({"uid": "a0", "response": GOOD}) + "\n" + json.dumps({"uid": "a1", "response": BAD}) + "\n")
    (d / "sft.sc.jsonl").write_text(json.dumps({"uid": "a0", "sc_samples": [GOOD, BAD]}) + "\n" + '{"uid": "a1", "sc_sa')  # torn line
    rows = {r["uid"]: r for r in load_responses(tmp_path, "dev", "sft")}
    assert rows["a0"]["sc_samples"] == [GOOD, BAD] and "sc_samples" not in rows["a1"]
    assert load_responses(tmp_path, "dev", "dpo") == []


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
    # a refusal halted by the `</answer>` stop string is a clean end, not a failure
    df.loc[0:5, "stop_reason"] = "stop_string"
    ok, info = gate.evaluate_gate(df, 0.99, 0.01, 0.03, 100)
    assert ok and info["stats"]["eot_rate"] == 0.94 and info["stats"]["clean_stop_rate"] == 1.0, json.dumps(info)
    df.loc[0:1, "stop_reason"] = "eos"  # <|end_of_text|> instead of <|eot_id|> still fails
    assert not gate.evaluate_gate(df, 0.99, 0.01, 0.03, 100)[0]
