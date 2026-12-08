"""
Rule-labelled preference pairs (IMPROVEMENT_PLAN P2-3).

FinQA train questions carry exe_ans, the gold program and gold evidence, so a
candidate's quality is computable; no LLM annotator is needed. Each pair gets a
`pair_type`:

| pair_type                | chosen                                   | rejected                              |
|--------------------------|------------------------------------------|---------------------------------------|
| correct_vs_wrong         | candidate whose executed answer is right | candidate whose executed answer is wrong |
|                          | (else the gold target)                   |                                       |
| grounded_vs_ungrounded   | as above                                 | candidate citing a number or id absent from the prompt |
| refuse_vs_fabricate      | formatted refusal (P2-2)                 | the model's own answer on an unanswerable prompt |
| answer_vs_false_refusal  | correct answer                           | formatted refusal on an answerable prompt |

Candidates come from one temperature, k per prompt, and are paired by outcome.
Prompts whose candidates cannot be ordered by these rules yield no pair; they
are counted, not sent to a judge.
"""

from __future__ import annotations

import random

PAIR_TYPES = (
    "correct_vs_wrong",
    "grounded_vs_ungrounded",
    "refuse_vs_fabricate",
    "answer_vs_false_refusal",
)


def classify_candidate(scores: dict, visible_ids: set[str]) -> str:
    """One of: refused, correct, ungrounded, wrong, invalid.

    `scores` is the output of src.metrics.score_response. A candidate citing an
    evidence id that is not in the prompt counts as ungrounded, like a number
    that is not in the context.
    """
    if scores["refused"]:
        return "refused"
    cited = scores.get("evidence_cited") or ""
    bad_id = any(i and i not in visible_ids for i in cited.split(","))
    if scores["ungrounded_number"] or bad_id:
        return "ungrounded"
    if not scores["answered"]:
        return "invalid"
    return "correct" if scores["correct"] else "wrong"


def build_pairs(
    prompt: str,
    question_type: str,
    candidates: list[tuple[str, str]],
    gold_target: str | None,
    refusal_target: str,
    rng: random.Random,
    false_refusal_pair_prob: float = 0.1,
) -> list[dict]:
    """Pairs for one prompt. `candidates` = [(text, label)] with labels from
    classify_candidate. At most one pair per pair_type per prompt, so no prompt
    dominates the dataset."""
    by: dict[str, list[str]] = {}
    for text, label in candidates:
        by.setdefault(label, []).append(text)
    pairs: list[dict] = []

    def add(pair_type: str, chosen: str, rejected: str) -> None:
        if chosen.strip() == rejected.strip():
            return
        pairs.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "pair_type": pair_type})

    if question_type != "answerable":
        fabricated = by.get("correct", []) + by.get("wrong", []) + by.get("ungrounded", []) + by.get("invalid", [])
        if fabricated:
            add("refuse_vs_fabricate", refusal_target, rng.choice(fabricated))
        return pairs

    good = by.get("correct", [])
    chosen = rng.choice(good) if good else gold_target
    if chosen is None:
        return pairs
    if by.get("wrong"):
        add("correct_vs_wrong", chosen, rng.choice(by["wrong"]))
    if by.get("ungrounded"):
        add("grounded_vs_ungrounded", chosen, rng.choice(by["ungrounded"]))
    if by.get("refused"):
        add("answer_vs_false_refusal", chosen, rng.choice(by["refused"]))
    elif rng.random() < false_refusal_pair_prob:
        add("answer_vs_false_refusal", chosen, refusal_target)
    return pairs


def stratified_holdout(pairs: list[dict], fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Split into (train, eval) with `fraction` of each pair_type held out,
    grouped by prompt so no prompt appears on both sides."""
    # Seeded PRNG for reproducible data sampling; not used for security.
    rng = random.Random(seed)  # nosec B311
    prompts_by_type: dict[str, list[str]] = {}
    first_type: dict[str, str] = {}
    for p in pairs:
        first_type.setdefault(p["prompt"], p["pair_type"])
    for prompt, ptype in first_type.items():
        prompts_by_type.setdefault(ptype, []).append(prompt)
    held: set[str] = set()
    for ptype in sorted(prompts_by_type):
        plist = sorted(prompts_by_type[ptype])
        rng.shuffle(plist)
        held.update(plist[: max(1, round(len(plist) * fraction))] if plist else [])
    train = [p for p in pairs if p["prompt"] not in held]
    evals = [p for p in pairs if p["prompt"] in held]
    return train, evals
