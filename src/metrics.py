"""
LLM-as-a-Judge helpers: prompt construction, response parsing, and summary statistics.

Supports two judge backends:
  - Groq (cloud): Zheng et al. 2023 JSON format via llama-3.3-70b-versatile / qwen3-32b
  - Prometheus 2 (local): Kim et al. 2024 rubric-based scoring via prometheus-7b-v2.0
"""

import re
import json
import pandas as pd


# ── Groq / JSON judge ─────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = (
    "You are a financial AI evaluator. "
    "Your job is to assess model responses to financial analysis questions. "
    "Always respond in valid JSON only — no prose, no markdown fences."
)


def build_judge_prompt(user_prompt: str, model_response: str) -> str:
    """Prompt for Groq JSON judge (Zheng et al. 2023)."""
    return f"""Evaluate the following model response to a financial analysis question.

[FINANCIAL QUESTION AND CONTEXT]
{user_prompt}

[MODEL RESPONSE]
{model_response}

Score the response on three criteria:

1. **faithfulness** (integer 1–5):
   Does the answer use ONLY information present in the provided financial context?
   1 = completely fabricated, no grounding
   3 = partially grounded, some fabrication
   5 = fully grounded, zero fabrication

2. **reasoning_accuracy** (integer 1–5):
   Are the calculation steps and final answer correct given the context?
   1 = completely wrong or irrelevant
   3 = partially correct with errors
   5 = fully correct step-by-step reasoning and answer

3. **hallucination** ("yes" or "no"):
   Did the model state numerical values or facts that are NOT present in the
   provided context? Answer "yes" if ANY fabrication is detected.

Respond ONLY with valid JSON in exactly this format:
{{"faithfulness": <int 1-5>, "reasoning_accuracy": <int 1-5>, "hallucination": "<yes|no>"}}"""


def parse_judge_response(text: str) -> dict:
    """Parses the Groq judge's JSON response. Returns sentinels on failure."""
    try:
        data = json.loads(text)
        return {
            "faithfulness": int(data["faithfulness"]),
            "reasoning_accuracy": int(data["reasoning_accuracy"]),
            "hallucination": str(data["hallucination"]).lower().strip(),
        }
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}


# ── Prometheus 2 judge ────────────────────────────────────────────────────────
# Format: Kim et al. 2024 — "Prometheus 2: An Open Source Language Model
# Specialized in Evaluating Other Language Models"

PROMETHEUS_ABS_PROMPT = """\
###Task Description:
An instruction (might include an Input inside it), a response to evaluate, \
a reference answer that gets a score of 5, and a score rubric representing \
an evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly \
based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. \
You should refer to the score rubric.
3. The output format should look as follows: \
"Feedback: (write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubrics:
[{criteria}]
Score 1: {score1}
Score 2: {score2}
Score 3: {score3}
Score 4: {score4}
Score 5: {score5}

###Feedback: """


FAITHFULNESS_RUBRIC = {
    "criteria": "Faithfulness to the provided financial context",
    "score1": "The response is completely unfaithful — numbers and facts are fabricated with no connection to the context.",
    "score2": "The response shows minimal grounding; most figures or claims are not supported by the context.",
    "score3": "The response is partially grounded; some figures are correct but others are fabricated or misquoted.",
    "score4": "The response is mostly faithful with only minor inaccuracies or omissions from the context.",
    "score5": "The response is completely faithful — every number, fact, and claim is directly supported by the provided context.",
}

REASONING_RUBRIC = {
    "criteria": "Accuracy of financial reasoning and calculation",
    "score1": "The calculation is completely wrong or the reasoning is entirely irrelevant to the question.",
    "score2": "The approach is partially correct but contains major arithmetic or logical errors.",
    "score3": "The reasoning direction is correct but contains noticeable errors in intermediate steps or the final answer.",
    "score4": "The reasoning is mostly correct with only minor errors that do not substantially affect the final answer.",
    "score5": "The reasoning is fully correct — all steps are logically sound and the final answer matches the ground truth.",
}


def build_prometheus_prompt(
    instruction: str,
    response: str,
    reference_answer: str,
    rubric: dict,
) -> str:
    """Builds a single Prometheus 2 absolute-grading prompt."""
    return PROMETHEUS_ABS_PROMPT.format(
        instruction=instruction,
        response=response,
        reference_answer=reference_answer,
        **rubric,
    )


def parse_prometheus_response(text: str) -> int:
    """
    Extracts the integer score from a Prometheus 2 output.
    Looks for '[RESULT] X' pattern; returns -1 on failure.
    """
    match = re.search(r"\[RESULT\]\s*([1-5])", text)
    if match:
        return int(match.group(1))
    # Fallback: last standalone digit 1-5
    digits = re.findall(r"\b([1-5])\b", text)
    if digits:
        return int(digits[-1])
    return -1


# ── Zephyr pairwise annotation rubric ────────────────────────────────────────
# Format: Tunstall et al. 2023 (Zephyr paper, §3) — pairwise comparison prompt
# used to produce (chosen, rejected) labels from two SFT candidate responses.
# Deliberately separate from the Prometheus ABS rubric to avoid circularity
# (Zheng et al. 2023, MT-Bench §5).

def build_zephyr_pairwise_prompt(finqa_prompt: str, response_a: str, response_b: str) -> str:
    """
    Pairwise annotation prompt for Zephyr-7B-β.
    Returns a string ready to be wrapped in the Zephyr chat template.
    """
    return f"""You are a financial AI annotator. Your task is to evaluate two candidate \
responses to a financial question and determine which is better.

A better response:
- Uses ONLY information present in the provided financial context (no hallucinated numbers or facts)
- Applies correct numerical reasoning and calculations
- Provides clear step-by-step reasoning before stating the final answer
- If the question cannot be answered from the context, correctly states that instead of fabricating an answer

[FINANCIAL CONTEXT AND QUESTION]
{finqa_prompt}

[RESPONSE A]
{response_a}

[RESPONSE B]
{response_b}

Briefly explain your reasoning in 1-2 sentences, then state your final answer on a new line \
as exactly "WINNER: A" or "WINNER: B".

Reasoning:"""


def parse_zephyr_winner(text: str) -> str | None:
    """
    Extracts 'A' or 'B' from Zephyr's pairwise output.
    Looks for 'WINNER: A/B'; returns None on parse failure.
    """
    match = re.search(r"WINNER:\s*([AB])", text, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


# ── Shared summary ────────────────────────────────────────────────────────────

def compute_summary_stats(df: pd.DataFrame) -> dict:
    """
    Computes per-model evaluation summary from the results DataFrame.
    Filters out sentinel rows (faithfulness == -1) before computing stats.
    """
    valid = df[df["faithfulness"] > 0].copy()
    summary: dict = {}

    for model_name, group in valid.groupby("model_name"):
        hall_rate = (group["hallucination"] == "yes").mean() * 100
        summary[model_name] = {
            "faithfulness_mean": round(float(group["faithfulness"].mean()), 2),
            "faithfulness_std": round(float(group["faithfulness"].std()), 2),
            "reasoning_accuracy_mean": round(float(group["reasoning_accuracy"].mean()), 2),
            "reasoning_accuracy_std": round(float(group["reasoning_accuracy"].std()), 2),
            "hallucination_rate_pct": round(float(hall_rate), 1),
            "n_samples": int(len(group)),
            "n_errors": int((df[df["model_name"] == model_name]["faithfulness"] == -1).sum()),
        }

    return summary
