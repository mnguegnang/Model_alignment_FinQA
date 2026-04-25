"""
LLM-as-a-Judge helpers: prompt construction, response parsing, and summary statistics.
Judge methodology follows Zheng et al. (2023) — MT-Bench / LLM-as-a-Judge.
"""

import json
import pandas as pd


JUDGE_SYSTEM_PROMPT = (
    "You are a financial AI evaluator. "
    "Your job is to assess model responses to financial analysis questions. "
    "Always respond in valid JSON only — no prose, no markdown fences."
)


def build_judge_prompt(user_prompt: str, model_response: str) -> str:
    """
    Constructs the evaluation prompt sent to the Groq judge model.

    Three criteria (inspired by Zheng et al., 2023):
      - faithfulness: grounding in the provided context
      - reasoning_accuracy: correctness of calculation steps and final answer
      - hallucination: binary flag for fabricated facts/numbers
    """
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
    """
    Parses the Groq judge's JSON response.
    Returns sentinel values (-1 / "error") on any parse failure so the eval
    loop never crashes — failures are flagged in the CSV for post-hoc review.
    """
    try:
        data = json.loads(text)
        return {
            "faithfulness": int(data["faithfulness"]),
            "reasoning_accuracy": int(data["reasoning_accuracy"]),
            "hallucination": str(data["hallucination"]).lower().strip(),
        }
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}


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
