"""
Shared data formatting utilities for training and evaluation.
Extracted from 02_run_sft.py to eliminate duplication across scripts.
"""

import copy

# Llama-3 base model chat template (base model has no built-in template; instruct models do)
LLAMA3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)


def format_finqa_context(example: dict) -> str:
    """Linearised financial context (pre-text + table + post-text) only."""
    pre_text = " ".join(example.get("pre_text", []))
    post_text = " ".join(example.get("post_text", []))
    table_rows = [
        " | ".join(str(cell) for cell in row)
        for row in example.get("table", [])
    ]
    table_text = "\n".join(table_rows)
    return f"Financial Context:\n{pre_text}\n\nTable:\n{table_text}\n\n{post_text}"


def format_finqa_to_prompt(example: dict) -> str:
    """
    Formats a raw FinQA JSON example into the user message string used across
    training (SFT/DPO) and evaluation (inference + judging).
    """
    context = format_finqa_context(example)
    question = example.get("qa", {}).get("question", "")

    return (
        f"{context}\n\n"
        f"Question: {question}\n"
        f"Analyze step-by-step, then provide the final answer."
    )


def apply_llama3_chat_template(tokenizer) -> None:
    """Sets the Llama-3 chat template on a tokenizer in-place."""
    tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE


def format_finqa_to_target(example: dict) -> str:
    """
    Gold assistant response for a FinQA example, in the <thought>/<answer>
    format used as the SFT training target. Also serves as the Prometheus 2
    'reference answer that gets a score of 5' — Kim et al. (2024) show judge
    correlation depends on reference quality, so the reference must contain
    the gold supporting facts and program, not just the bare number.
    """
    qa_block = example.get("qa", {})
    supporting_facts = qa_block.get("gold_inds", {})
    reasoning_program = qa_block.get("program", "No program provided")
    final_answer = str(qa_block.get("exe_ans", "Unknown"))
    thought = f"Supporting Facts: {supporting_facts}\nReasoning Steps: {reasoning_program}"
    return f"<thought>\n{thought}\n</thought>\n<answer>\n{final_answer}\n</answer>"


def make_unanswerable(example: dict) -> dict | None:
    """
    Builds an unanswerable variant of a FinQA example by deleting the gold
    evidence from the context (SQuAD 2.0-style unanswerable augmentation).
    The question is kept; with its supporting facts removed, the only faithful
    response is a refusal.

    FinQA gold_inds conventions (verified against the released test split):
      - 'table_k' indexes example['table'] rows directly
      - 'text_k'  indexes the concatenation pre_text + post_text

    Returns a deep-copied, evidence-stripped example, or None when the example
    has no gold indices to remove (nothing would change → still answerable).
    """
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
    stripped["table"] = [
        row for i, row in enumerate(example.get("table", [])) if i not in table_idx
    ]
    pre_text = example.get("pre_text", [])
    combined = pre_text + example.get("post_text", [])
    kept = [(i, s) for i, s in enumerate(combined) if i not in text_idx]
    n_pre = len(pre_text)
    stripped["pre_text"] = [s for i, s in kept if i < n_pre]
    stripped["post_text"] = [s for i, s in kept if i >= n_pre]
    return stripped
