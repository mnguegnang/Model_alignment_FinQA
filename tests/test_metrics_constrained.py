import re

from src.constrained import build_response_regex, matches_grammar, number_surface_forms
from src.data_formatting import REFUSAL_TARGET_V2, format_finqa_to_prompt, format_finqa_to_target
from src.metrics import evidence_scores, extract_evidence_ids, score_response

TABLE = [["", "2014", "2013"], ["revenue", "$ 5829", "$ 5735"]]
PROMPT = "Financial Context:\n\nTable:\n[table_0]  | 2014 | 2013\n[table_1] revenue | $ 5829 | $ 5735\n\nQuestion: change?"


def test_executed_answer_overrides_wrong_tag():
    resp = "<thought>\nSupporting Facts: {'table_1': ''}\nReasoning Steps: subtract(5829, 5735)\n</thought>\n<answer>\n93.0\n</answer>"
    s = score_response(resp, PROMPT, "answerable", "94.0", "subtract(5829, 5735)", ["table_1"], TABLE)
    assert s["executed_answer"] == "94.0" and s["correct"] and not s["tag_correct"] and s["tag_exec_disagree"]
    assert s["program_correct"] and s["evidence_precision"] == 1.0 and s["evidence_recall"] == 1.0


def test_non_executable_program_is_abstention():
    resp = "<thought>\nEvidence: table_1\nReasoning Steps: subtract(5829)\n</thought>"
    s = score_response(resp, PROMPT, "answerable", "94.0", "subtract(5829, 5735)", ["table_1"], TABLE)
    assert not s["answered"] and s["correct"] is False and not s["refused"]


def test_refusal_and_unanswerable():
    s = score_response(REFUSAL_TARGET_V2, PROMPT, "unanswerable", None, None, [], TABLE)
    assert s["refused"] and not s["answered"] and s["correct"] is None


def test_ungrounded_number_flagged():
    resp = "<thought>\nEvidence: table_1\nReasoning Steps: subtract(7777, 5735)\n</thought>"
    s = score_response(resp, PROMPT, "answerable", "94.0", "subtract(5829, 5735)", ["table_1"], TABLE)
    assert s["ungrounded_number"] and s["answered"] and s["correct"] is False


def test_evidence_parsing():
    assert extract_evidence_ids("Evidence: table_1, text_3\nReasoning Steps: x") == ["table_1", "text_3"]
    assert extract_evidence_ids("Evidence: none\n") == []
    assert evidence_scores(["table_1", "text_9"], ["table_1"]) == (0.5, 1.0)
    assert evidence_scores(None, ["table_1"]) == (None, None)


def test_grammar_accepts_gold_and_refusal_rejects_ungrounded(test_split):
    for ex in test_split[:200]:
        prompt = format_finqa_to_prompt(ex, "v2")
        pat = build_response_regex(ex, prompt)
        re.compile(pat)
        assert matches_grammar(format_finqa_to_target(ex, "v2"), pat)
        assert matches_grammar(REFUSAL_TARGET_V2, pat)
    ex = test_split[0]
    pat = build_response_regex(ex, format_finqa_to_prompt(ex, "v2"))
    assert not matches_grammar("<thought>\nEvidence: table_1\nReasoning Steps: add(98765.4321, 1)\n</thought>", pat)
    assert not matches_grammar("<thought>\nEvidence: table_999\nReasoning Steps: add(const_1, const_1)\n</thought>", pat)


def test_grammar_covers_all_test_gold_targets(test_split):
    """P1-4: the grammar must not forbid the gold program (8,280/8,281 over all splits)."""
    miss = [
        ex["id"]
        for ex in test_split
        if not matches_grammar(format_finqa_to_target(ex, "v2"), build_response_regex(ex, format_finqa_to_prompt(ex, "v2")))
    ]
    assert miss == []


def test_number_surface_forms():
    f = number_surface_forms("$ 5,735.0 and 22% and $ .76")
    assert {"5735.0", "5735", "22%", "22", ".76", "0.76"} <= f
