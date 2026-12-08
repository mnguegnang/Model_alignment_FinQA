"""
Single source of truth for prompts, targets and unanswerable variants.

Every script (SFT, preference building, evaluation, DSPy) imports from here;
no script keeps its own copy of the template or the prompt (P0-6, P2-1 item 4).

Two prompt/target formats exist:

  v1 (legacy) — the format the April/July adapters were trained on. Sentences
      are joined with spaces, table rows are not numbered, and the target cites
      `Supporting Facts: {dict}` and ends with a numeric <answer>. Kept only so
      the old adapters can still be evaluated in the format they know.

  v2 (current, P2-1) — every text sentence and table row carries its FinQA
      index ([text_12], [table_3]); the target lists the visible evidence ids
      and the program, and leaves the number to the executor (P1-1):

          <thought>
          Evidence: table_1, table_8
          Reasoning Steps: subtract(5829, 5735)
          </thought>

      Refusals use the same shape (P2-2):

          <thought>
          Evidence: none
          Reasoning Steps: none
          </thought>
          <answer>
          I cannot answer this based on the provided text.
          </answer>

FinQA index conventions (verified on the pinned train split: text 3180/3180,
table 7491/7512 gold_inds entries consistent):
  - 'table_k' indexes example['table'] rows directly (row 0 is the header)
  - 'text_k'  indexes the concatenation pre_text + post_text
"""

from __future__ import annotations

import copy
import random
import re

from src.generation import REFUSAL_PHRASE

PROMPT_VERSIONS = ("v1", "v2")

# Llama-3 base model chat template (the base model ships none).
LLAMA3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)

V1_INSTRUCTION = "Analyze step-by-step, then provide the final answer."
V2_INSTRUCTION = (
    "List the ids of the evidence you use, then write the FinQA program that computes the answer. "
    f'If the context does not contain the information needed, answer exactly: "{REFUSAL_PHRASE}"'
)
EVIDENCE_STEP_INSTRUCTION = "List only the ids of the evidence needed to answer the question."

REFUSAL_TARGET_V2 = "<thought>\nEvidence: none\nReasoning Steps: none\n</thought>\n" f"<answer>\n{REFUSAL_PHRASE}\n</answer>"

UNANSWERABLE_TYPES = ("evidence_deleted", "period_swap", "cross_document")


def apply_llama3_chat_template(tokenizer) -> None:
    """Sets the Llama-3 chat template on a tokenizer in-place."""
    tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE


# ── v1 (legacy) ───────────────────────────────────────────────────────────────


def format_finqa_context(example: dict) -> str:
    """v1 linearised context (pre-text + table + post-text), no indices."""
    pre_text = " ".join(example.get("pre_text", []))
    post_text = " ".join(example.get("post_text", []))
    table_rows = [" | ".join(str(cell) for cell in row) for row in example.get("table", [])]
    table_text = "\n".join(table_rows)
    return f"Financial Context:\n{pre_text}\n\nTable:\n{table_text}\n\n{post_text}"


def format_finqa_target_v1(example: dict) -> str:
    qa = example.get("qa", {})
    thought = f"Supporting Facts: {qa.get('gold_inds', {})}\nReasoning Steps: {qa.get('program', 'No program provided')}"
    return f"<thought>\n{thought}\n</thought>\n<answer>\n{qa.get('exe_ans', 'Unknown')}\n</answer>"


# ── v2 (indexed) ──────────────────────────────────────────────────────────────


def format_finqa_context_v2(example: dict, keep_ids: set[str] | None = None) -> str:
    """Indexed context. `keep_ids` (P3-1) restricts it to the selected evidence;
    the table header row is always kept so a kept row stays interpretable."""
    pre = list(example.get("pre_text", []))
    post = list(example.get("post_text", []))
    table = example.get("table", [])

    def keep(key: str) -> bool:
        return keep_ids is None or key in keep_ids

    lines = ["Financial Context:"]
    lines += [f"[text_{i}] {s}" for i, s in enumerate(pre) if keep(f"text_{i}")]
    lines.append("")
    lines.append("Table:")
    for i, row in enumerate(table):
        if i == 0 or keep(f"table_{i}"):
            lines.append(f"[table_{i}] " + " | ".join(str(c) for c in row))
    lines.append("")
    n_pre = len(pre)
    lines += [f"[text_{n_pre + j}] {s}" for j, s in enumerate(post) if keep(f"text_{n_pre + j}")]
    return "\n".join(lines).rstrip()


def visible_evidence_ids(example: dict) -> list[str]:
    n_text = len(example.get("pre_text", [])) + len(example.get("post_text", []))
    return [f"text_{i}" for i in range(n_text)] + [f"table_{i}" for i in range(len(example.get("table", [])))]


def gold_evidence_ids(example: dict) -> list[str]:
    """Gold evidence ids in a stable order (table first, then text, by index)."""
    keys = list(example.get("qa", {}).get("gold_inds", {}).keys())

    def sort_key(k: str) -> tuple[int, int]:
        kind, _, num = k.rpartition("_")
        return (0 if kind == "table" else 1, int(num) if num.isdigit() else 0)

    return sorted(keys, key=sort_key)


def format_finqa_target_v2(example: dict) -> str:
    qa = example.get("qa", {})
    evidence = ", ".join(gold_evidence_ids(example)) or "none"
    program = str(qa.get("program", "")).strip()
    return f"<thought>\nEvidence: {evidence}\nReasoning Steps: {program}\n</thought>"


def format_evidence_step_target(example: dict) -> str:
    return "Evidence: " + (", ".join(gold_evidence_ids(example)) or "none")


# ── Version dispatch ──────────────────────────────────────────────────────────


def format_finqa_to_prompt(example: dict, version: str = "v2") -> str:
    """User message for a FinQA example, in the requested prompt format."""
    question = example.get("qa", {}).get("question", "")
    if version == "v1":
        return f"{format_finqa_context(example)}\n\nQuestion: {question}\n{V1_INSTRUCTION}"
    if version == "v2":
        return f"{format_finqa_context_v2(example)}\n\nQuestion: {question}\n{V2_INSTRUCTION}"
    raise ValueError(f"unknown prompt version {version!r}")


def format_evidence_step_prompt(example: dict) -> str:
    """P3-1 step 1: choose evidence ids only."""
    question = example.get("qa", {}).get("question", "")
    return f"{format_finqa_context_v2(example)}\n\nQuestion: {question}\n{EVIDENCE_STEP_INSTRUCTION}"


def format_program_step_prompt(example: dict, evidence_ids: list[str]) -> str:
    """P3-1 step 2: the program prompt over the selected evidence only."""
    question = example.get("qa", {}).get("question", "")
    context = format_finqa_context_v2(example, keep_ids=set(evidence_ids))
    return f"{context}\n\nQuestion: {question}\n{V2_INSTRUCTION}"


def format_finqa_to_target(example: dict, version: str = "v2") -> str:
    if version == "v1":
        return format_finqa_target_v1(example)
    if version == "v2":
        return format_finqa_target_v2(example)
    raise ValueError(f"unknown prompt version {version!r}")


def refusal_target(version: str = "v2") -> str:
    return REFUSAL_TARGET_V2 if version == "v2" else REFUSAL_PHRASE


# ── Unanswerable variants (P0-4) ──────────────────────────────────────────────


def _gold_numeric_operands(example: dict) -> list[str]:
    from src.finqa_executor import program_operands

    return program_operands(str(example.get("qa", {}).get("program", "")))


def answer_still_derivable(example: dict) -> bool:
    """True when every numeric operand of the gold program is still present in
    the (possibly stripped) context — the example is then still answerable and
    must not be labelled 'refuse'. Examples with no numeric operand (table-only
    programs) count as not derivable, matching the plan's Appendix A."""
    from src.metrics import context_number_set, is_grounded, normalize_number

    operands = _gold_numeric_operands(example)
    if not operands:
        return False
    ctx = context_number_set(format_finqa_context(example))
    for op in operands:
        value = normalize_number(op)
        # normalize_number('12%') == 12.0, and the context number set parses
        # '12%' the same way, so percent operands compare like plain numbers.
        if value is None:
            return False
        if not is_grounded(value, ctx):
            return False
    return True


def make_unanswerable(example: dict) -> dict | None:
    """Evidence deletion (SQuAD 2.0-style). Returns None when nothing can be
    deleted, or when the answer stays derivable after deletion (P0-4 leak)."""
    gold_keys = list(example.get("qa", {}).get("gold_inds", {}).keys())
    table_idx, text_idx = set(), set()
    for key in gold_keys:
        kind, _, num = key.rpartition("_")
        if not num.isdigit():
            continue
        if kind == "table":
            table_idx.add(int(num))
        elif kind == "text":
            text_idx.add(int(num))
    if not table_idx and not text_idx:
        return None

    stripped = copy.deepcopy(example)
    stripped["table"] = [row for i, row in enumerate(example.get("table", [])) if i not in table_idx]
    pre_text = example.get("pre_text", [])
    combined = pre_text + example.get("post_text", [])
    kept = [(i, s) for i, s in enumerate(combined) if i not in text_idx]
    n_pre = len(pre_text)
    stripped["pre_text"] = [s for i, s in kept if i < n_pre]
    stripped["post_text"] = [s for i, s in kept if i >= n_pre]
    if answer_still_derivable(stripped):
        return None
    stripped["unanswerable_type"] = "evidence_deleted"
    return stripped


_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


def make_period_swap(example: dict, rng: random.Random) -> dict | None:
    """Entity/period swap: replace a year in the question with one that occurs
    nowhere in the context (checked by string search). None when the question
    has no year or no absent year can be found."""
    qa = example.get("qa", {})
    question = str(qa.get("question", ""))
    years = _YEAR_RE.findall(question)
    if not years:
        return None
    # Some FinQA questions quote their own operands ("... a $ 367 million
    # after-tax gain ( $ 581 million pretax )"); those stay answerable whatever
    # the year, so they are not used.
    from src.metrics import context_number_set, is_grounded, normalize_number

    q_numbers = context_number_set(_YEAR_RE.sub(" ", question))
    operands = [normalize_number(o) for o in _gold_numeric_operands(example)]
    if any(v is not None and is_grounded(v, q_numbers) for v in operands):
        return None
    context_text = format_finqa_context(example)
    present = set(_YEAR_RE.findall(context_text)) | set(years)
    old = years[0]
    candidates = [str(y) for y in range(int(old) - 12, int(old) + 13) if str(y) not in present]
    # A year adjacent to the real one looks most like an answerable question.
    candidates.sort(key=lambda y: abs(int(y) - int(old)))
    candidates = [y for y in candidates if str(y) not in context_text][:4]
    if not candidates:
        return None
    new = rng.choice(candidates)
    swapped = copy.deepcopy(example)
    swapped["qa"]["question"] = re.sub(rf"\b{old}\b", new, question)
    swapped["unanswerable_type"] = "period_swap"
    swapped["swap"] = {"from": old, "to": new}
    return swapped


def make_cross_document(example: dict, donor: dict) -> dict | None:
    """Cross-document: the question of `example` over the context of a
    different filing. None when the donor is the same filing or when the
    question's gold operands happen to be in the donor context."""
    from src.finqa_data import filing_of

    if filing_of(example) == filing_of(donor):
        return None
    mixed = copy.deepcopy(donor)
    mixed["qa"] = copy.deepcopy(example.get("qa", {}))
    mixed["id"] = example.get("id")
    mixed["donor_id"] = donor.get("id")
    if answer_still_derivable(mixed):
        return None
    mixed["unanswerable_type"] = "cross_document"
    return mixed


def build_unanswerable_set(
    records: list[dict],
    n: int,
    seed: int,
    types: tuple[str, ...] = UNANSWERABLE_TYPES,
) -> list[dict]:
    """Exactly `n` unanswerable items from `records`, balanced across `types`,
    drawn by their own seeded sample over ALL indices (P0-2: never from the
    leftovers of the answerable sample). Raises if `n` cannot be met."""
    # Seeded PRNG for reproducible data sampling; not used for security.
    rng = random.Random(seed)  # nosec B311
    order = list(range(len(records)))
    rng.shuffle(order)
    per_type = {t: n // len(types) + (1 if i < n % len(types) else 0) for i, t in enumerate(types)}
    out: list[dict] = []
    for utype in types:
        made = 0
        for pos, idx in enumerate(order):
            if made >= per_type[utype]:
                break
            rec = records[idx]
            if utype == "evidence_deleted":
                item = make_unanswerable(rec)
            elif utype == "period_swap":
                item = make_period_swap(rec, rng)
            else:
                donor = records[order[(pos + len(order) // 2) % len(order)]]
                item = make_cross_document(rec, donor)
            if item is None:
                continue
            item["source_id"] = rec["id"]
            out.append(item)
            made += 1
        if made != per_type[utype]:
            raise RuntimeError(f"only {made}/{per_type[utype]} {utype} items could be built")
        # Each type walks the order from a different offset to reduce overlap.
        order = order[len(order) // 3 :] + order[: len(order) // 3]
    if len(out) != n:
        raise RuntimeError(f"built {len(out)} unanswerable items, expected {n}")
    return out
