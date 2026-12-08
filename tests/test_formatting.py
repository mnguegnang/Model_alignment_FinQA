import random

import pytest

from src.data_formatting import (
    REFUSAL_TARGET_V2,
    answer_still_derivable,
    build_unanswerable_set,
    format_finqa_context_v2,
    format_finqa_to_prompt,
    format_finqa_to_target,
    format_program_step_prompt,
    make_cross_document,
    make_period_swap,
    make_unanswerable,
)
from src.finqa_data import filing_of


def test_v2_prompt_numbers_every_row_and_sentence(test_split):
    ex = test_split[0]
    p = format_finqa_to_prompt(ex, "v2")
    for k in ex["qa"]["gold_inds"]:
        assert f"[{k}]" in p  # every gold id is visible to the model (P2-1)
    n_text = len(ex["pre_text"]) + len(ex["post_text"])
    assert p.count("[text_") == n_text and p.count("[table_") == len(ex["table"])


def test_v2_target_has_no_numeric_answer(test_split):
    t = format_finqa_to_target(test_split[0], "v2")
    assert t.startswith("<thought>\nEvidence: ") and "Reasoning Steps:" in t and "<answer>" not in t


def test_v1_format_unchanged(test_split):
    ex = test_split[0]
    p = format_finqa_to_prompt(ex, "v1")
    assert p.endswith("Analyze step-by-step, then provide the final answer.") and "[text_" not in p
    assert "<answer>" in format_finqa_to_target(ex, "v1")


def test_refusal_target_shape():
    assert REFUSAL_TARGET_V2.startswith("<thought>\nEvidence: none\nReasoning Steps: none")
    assert "I cannot answer this based on the provided text." in REFUSAL_TARGET_V2


def test_evidence_restriction_keeps_header(test_split):
    ex = test_split[0]
    ids = list(ex["qa"]["gold_inds"])
    ctx = format_finqa_context_v2(ex, keep_ids=set(ids))
    assert "[table_0]" in ctx
    assert all(f"[{i}]" in ctx for i in ids)
    assert "Question:" in format_program_step_prompt(ex, ids)


def test_deletion_leak_is_zero_on_test(test_split):
    """P0-4 acceptance: no evidence-deleted item keeps all gold operands."""
    made = [u for u in (make_unanswerable(ex) for ex in test_split) if u is not None]
    assert made and not any(answer_still_derivable(u) for u in made)
    assert len(made) < len(test_split)  # the leaking ~7% were removed


def test_period_swap_year_absent_from_context(test_split):
    rng = random.Random(0)
    n = 0
    for ex in test_split[:300]:
        s = make_period_swap(ex, rng)
        if s is None:
            continue
        n += 1
        assert s["swap"]["to"] in s["qa"]["question"]
        assert s["swap"]["to"] not in format_finqa_to_prompt(ex, "v1").split("Question:")[0]
    assert n > 20


def test_cross_document_needs_other_filing(test_split):
    a, b = test_split[0], next(r for r in test_split if filing_of(r) != filing_of(test_split[0]))
    assert make_cross_document(a, a) is None
    mixed = make_cross_document(a, b)
    if mixed is not None:
        assert mixed["qa"]["question"] == a["qa"]["question"] and mixed["table"] == b["table"]


def test_unanswerable_set_exact_and_balanced(test_split):
    items = build_unanswerable_set(test_split, 30, seed=1)
    assert len(items) == 30
    assert {
        t: sum(i["unanswerable_type"] == t for i in items) for t in ("evidence_deleted", "period_swap", "cross_document")
    } == {"evidence_deleted": 10, "period_swap": 10, "cross_document": 10}
    with pytest.raises(RuntimeError):
        build_unanswerable_set(test_split[:5], 30, seed=1)
