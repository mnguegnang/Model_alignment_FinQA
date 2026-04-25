"""
Shared data formatting utilities for training and evaluation.
Extracted from 02_run_sft.py to eliminate duplication across scripts.
"""

# Llama-3 base model chat template (base model has no built-in template; instruct models do)
LLAMA3_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}"
    "{% endif %}"
)


def format_finqa_to_prompt(example: dict) -> str:
    """
    Formats a raw FinQA JSON example into the user message string used across
    training (SFT/DPO) and evaluation (inference + judging).
    """
    pre_text = " ".join(example.get("pre_text", []))
    post_text = " ".join(example.get("post_text", []))
    table_rows = [
        " | ".join(str(cell) for cell in row)
        for row in example.get("table", [])
    ]
    table_text = "\n".join(table_rows)
    context = f"Financial Context:\n{pre_text}\n\nTable:\n{table_text}\n\n{post_text}"

    qa_block = example.get("qa", {})
    question = qa_block.get("question", "")

    return (
        f"{context}\n\n"
        f"Question: {question}\n"
        f"Analyze step-by-step, then provide the final answer."
    )


def apply_llama3_chat_template(tokenizer) -> None:
    """Sets the Llama-3 chat template on a tokenizer in-place."""
    tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE
