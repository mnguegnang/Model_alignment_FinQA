"""
LLM-as-a-Judge helpers: prompt construction, response parsing, and summary statistics.

Supports two judge backends:
  - Groq (cloud): Zheng et al. 2023 JSON format via llama-3.3-70b-versatile / qwen3-32b
  - Prometheus 2 (local): Kim et al. 2024 rubric-based scoring via prometheus-7b-v2.0
"""

import re
import json
import numpy as np
import pandas as pd

from src.generation import REFUSAL_PHRASE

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
    Accepts '[RESULT] X' (the format Prometheus is trained to emit) or a
    bare score on the final line. Returns -1 on failure — a loose
    "any digit in the text" fallback is deliberately avoided, since feedback
    prose routinely contains digits and would silently corrupt scores.
    """
    match = re.search(r"\[RESULT\]\s*:?\s*\(?\s*([1-5])", text)
    if match:
        return int(match.group(1))
    last_line = text.strip().splitlines()[-1].strip() if text.strip() else ""
    match = re.fullmatch(r"(?:Score\s*[::]\s*)?([1-5])\.?", last_line)
    if match:
        return int(match.group(1))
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


def resolve_position_swapped(winner_original: str | None, winner_swapped: str | None) -> str | None:
    """
    Position-bias mitigation for pairwise annotation (Zheng et al. 2023, §3.2):
    each pair is judged twice with the response order swapped, and only
    order-consistent verdicts are kept.

    `winner_original` is the verdict on (resp_1 as A, resp_2 as B);
    `winner_swapped`  is the verdict on (resp_2 as A, resp_1 as B).
    Returns 'A' if resp_1 won both orders, 'B' if resp_2 won both orders,
    and None for inconsistent or unparseable verdicts.
    """
    if winner_original == "A" and winner_swapped == "B":
        return "A"
    if winner_original == "B" and winner_swapped == "A":
        return "B"
    return None


# ── Deterministic metrics (no LLM required) ──────────────────────────────────
# Huyen, *AI Engineering* ch. 3–4: prefer exact / functional-correctness
# evaluation whenever ground truth exists. FinQA ships executable programs and
# `exe_ans`, so execution-answer exact match is the primary metric; LLM judges
# are secondary. Same discipline as DSPy: metrics are plain Python functions.

# Comma groups restricted to exactly 3 digits (thousands separators) so that
# program arguments like 'subtract(5829,5735)' parse as two numbers, not one.
_NUMBER_RE = re.compile(r"(?<![#\w])-?\$?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")

# Constants that legitimately appear in reasoning without being in the context
# (percent conversions, unit scaling, trivial operands).
_TRIVIAL_CONSTANTS = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 100.0, 1000.0, 1000000.0}

# millions↔thousands↔units and percent↔fraction rescalings routinely used in
# financial texts ("$ 5,735 million" vs "5735").
_SCALE_FACTORS = (1.0, 100.0, 0.01, 1000.0, 0.001, 1e6, 1e-6)


def normalize_number(raw: str) -> float | None:
    """'$ 5,735.2', '-2.04%', '(1,974)' → float; None when not numeric."""
    if raw is None:
        return None
    s = str(raw).strip().rstrip(".")
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("$", "").replace("%", "").replace(",", "").replace(" ", "")
    try:
        value = float(s)
    except ValueError:
        return None
    return -value if negative else value


def extract_final_answer(response: str) -> str | None:
    """Content of the first <answer>...</answer> block; None when absent."""
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", str(response), re.DOTALL)
    return match.group(1).strip() if match else None


_THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?(?:</thought>|$)", re.DOTALL)
_ANSWER_TAG_RE = re.compile(r"</?answer>")


def is_refusal(text: str) -> bool:
    """True when the model's *answer* is the verbatim refusal sentence.

    v2: the <answer> block holds the sentence. v1 / a stop-string cut: the
    response, with its <thought> block and answer tags removed, is the sentence.
    A response that merely contains the sentence elsewhere — e.g. the base model
    echoing the prompt's instruction 'answer exactly: "I cannot answer …"' — is
    not a refusal (RESULTS_REPORT.md §5 issue 1; H3)."""
    phrase = REFUSAL_PHRASE.lower().rstrip(".")
    text = str(text)
    answer = extract_final_answer(text)
    if answer is not None:
        return answer.strip().strip('"').lower().rstrip(".") == phrase
    rest = _ANSWER_TAG_RE.sub("", _THOUGHT_BLOCK_RE.sub("", text))
    return rest.strip().strip('"').lower().rstrip(".") == phrase


def answers_match(ground_truth: str, predicted: str | None, rel_tol: float = 0.005) -> bool:
    """
    Exact-match against FinQA's `exe_ans`. Numeric comparison with 0.5%
    relative tolerance plus percent↔fraction equivalence (FinQA answers mix
    '0.144' and '14.4%' conventions); string comparison for yes/no answers.
    """
    if predicted is None:
        return False
    gt_num, pred_num = normalize_number(ground_truth), normalize_number(predicted)
    if gt_num is not None and pred_num is not None:
        for scale in (1.0, 100.0, 0.01):
            scaled = pred_num * scale
            if abs(gt_num - scaled) <= max(1e-4, abs(gt_num) * rel_tol):
                return True
        return False
    return str(ground_truth).strip().lower() == str(predicted).strip().lower()


# ── FinQA program accuracy ───────────────────────────────────────────────────
# Chen et al. 2021 (FinQA, arXiv:2109.00122, §5) report TWO metrics: execution
# accuracy (does the final number match `exe_ans`) and program accuracy (is the
# reasoning program itself right). Execution accuracy alone cannot separate
# "right answer for the right reason" from a lucky hit — measured on this
# project's own eval responses, the two signals disagree on ~18% of samples
# (5-6% right answer via a wrong program; 12-13% right program with an
# arithmetic slip). Both are needed.

_PROGRAM_OP_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)")
# FinQA's DSL: add/multiply are commutative, so operand order is not meaningful.
_COMMUTATIVE_OPS = {"add", "multiply"}


def extract_program(response: str) -> str | None:
    """Pulls the 'Reasoning Steps: <program>' line out of a model response."""
    match = re.search(r"Reasoning Steps:\s*(.+?)(?:\n|</thought>|$)", str(response), re.IGNORECASE)
    if not match:
        return None
    program = match.group(1).strip()
    return program or None


def _normalize_operand(token: str) -> str:
    """Canonical form for one program operand: '#0' refs kept, 'const_100' →
    '100', numbers normalised so '$ 5,735.0' and '5735' compare equal."""
    token = token.strip()
    if token.startswith("#"):
        return token.lower()
    if token.lower().startswith("const_"):
        token = token[len("const_") :]
    value = normalize_number(token)
    if value is None:
        return token.lower()
    return f"{round(value, 6):g}"


# A comma inside a number ("$ 5,735") is a thousands separator, not an argument
# separator — but "subtract(1000, 234)" is a genuine 2-argument call. FinQA DSL
# operations are binary, so arity disambiguates: only collapse separators when
# the naive split produced too many arguments.
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?![\d.]))")


def _split_args(raw_args: str) -> list[str]:
    args = [a for a in raw_args.split(",") if a.strip()]
    if len(args) <= 2:
        return args
    collapsed = [a for a in _THOUSANDS_COMMA_RE.sub("", raw_args).split(",") if a.strip()]
    return collapsed if len(collapsed) == 2 else args


def parse_program(program: str) -> list[tuple[str, list[str]]]:
    """'subtract(5829, 5735), divide(#0, 5735)' →
    [('subtract', ['5829','5735']), ('divide', ['#0','5735'])]
    (commutative operands sorted, so operand order never causes a false miss)."""
    parsed: list[tuple[str, list[str]]] = []
    for match in _PROGRAM_OP_RE.finditer(str(program)):
        name = match.group(1).strip().lower()
        args = [_normalize_operand(a) for a in _split_args(match.group(2))]
        if name in _COMMUTATIVE_OPS:
            args = sorted(args)
        parsed.append((name, args))
    return parsed


def programs_match(gold_program: str | None, predicted_program: str | None) -> bool:
    """Program accuracy: structural equivalence of the two operation sequences."""
    if not gold_program or not predicted_program:
        return False
    gold_ops = parse_program(gold_program)
    pred_ops = parse_program(predicted_program)
    return bool(gold_ops) and gold_ops == pred_ops


def extract_cited_numbers(response: str) -> list[float]:
    """
    Numbers cited in the <thought> block (supporting facts + program operands).
    Numbers in <answer> are excluded — they are computed, so absence from the
    context is expected. Trivial constants are filtered out.
    """
    match = re.search(r"<thought>(.*?)</thought>", str(response), re.DOTALL)
    if not match:
        return []
    values = []
    for raw in _NUMBER_RE.findall(match.group(1)):
        value = normalize_number(raw)
        if value is not None and abs(value) not in _TRIVIAL_CONSTANTS:
            values.append(value)
    return values


def context_number_set(context: str) -> set[float]:
    """All numeric values present in the provided context/prompt."""
    values = set()
    for raw in _NUMBER_RE.findall(str(context)):
        value = normalize_number(raw)
        if value is not None:
            values.add(value)
    return values


def is_grounded(value: float, context_numbers: set[float], rel_tol: float = 1e-6) -> bool:
    """A cited number is grounded if it (or a unit/percent rescaling) appears in the context."""
    for scale in _SCALE_FACTORS:
        scaled = value * scale
        for ctx in context_numbers:
            if abs(ctx - scaled) <= max(1e-9, abs(ctx) * rel_tol):
                return True
    return False


def grounding_report(response: str, context: str) -> dict:
    """
    Deterministic hallucination check: which numbers cited in <thought> are
    absent from the context? Unlike the previous proxy (reasoning score ≤ 2),
    this measures fabrication directly — a wrong subtraction is an accuracy
    error, not a hallucination.
    """
    cited = extract_cited_numbers(response)
    ctx_numbers = context_number_set(context)
    ungrounded = [v for v in cited if not is_grounded(v, ctx_numbers)]
    return {
        "n_cited": len(cited),
        "n_ungrounded": len(ungrounded),
        "ungrounded": ungrounded,
        "hallucinated": len(ungrounded) > 0,
    }


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean — n=100 differences need uncertainty."""
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


# ── Judge-vs-human agreement (judge calibration) ─────────────────────────────
# Huyen, *AI Engineering* ch. 4 ("evaluate your evaluator") and Zheng et al.
# 2023 (MT-Bench §4): an LLM judge earns trust only through measured agreement
# with human labels. Raw accuracy is misleading under class imbalance — a
# judge that always says "hallucinated" scores 85% on an 85%-hallucinated set
# while carrying zero information — so agreement is reported as Cohen's kappa
# (Cohen 1960), which corrects for chance agreement. For the ordinal 1-5
# faithfulness score, quadratic-weighted kappa (Cohen 1968) charges a judge
# off by one point far less than one off by four.


def cohen_kappa(labels_a, labels_b) -> float:
    """Cohen's kappa for two paired label sequences (any hashable categories).
    Returns nan for empty input; 1.0 for perfect agreement even when chance
    agreement is 1 (single-category degenerate case)."""
    a = list(labels_a)
    b = list(labels_b)
    if len(a) != len(b):
        raise ValueError(f"paired sequences differ in length: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return float("nan")
    categories = sorted(set(a) | set(b), key=str)
    p_observed = sum(x == y for x, y in zip(a, b)) / n
    p_chance = sum((a.count(c) / n) * (b.count(c) / n) for c in categories)
    if p_chance >= 1.0:
        return 1.0 if p_observed >= 1.0 else 0.0
    return (p_observed - p_chance) / (1.0 - p_chance)


def weighted_kappa(scores_a, scores_b, min_score: int = 1, max_score: int = 5) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal scores in [min_score, max_score]."""
    a = np.asarray(list(scores_a), dtype=int)
    b = np.asarray(list(scores_b), dtype=int)
    if a.size != b.size:
        raise ValueError(f"paired sequences differ in length: {a.size} vs {b.size}")
    if a.size == 0:
        return float("nan")
    k = max_score - min_score + 1
    a_idx, b_idx = a - min_score, b - min_score

    observed = np.zeros((k, k))
    for i, j in zip(a_idx, b_idx):
        observed[i, j] += 1
    observed /= a.size

    marg_a = observed.sum(axis=1)
    marg_b = observed.sum(axis=0)
    expected = np.outer(marg_a, marg_b)

    idx = np.arange(k)
    weights = ((idx[:, None] - idx[None, :]) ** 2) / ((k - 1) ** 2)

    expected_disagreement = float((weights * expected).sum())
    if expected_disagreement == 0.0:
        return 1.0 if float((weights * observed).sum()) == 0.0 else 0.0
    return 1.0 - float((weights * observed).sum()) / expected_disagreement


def kappa_bootstrap_ci(
    labels_a,
    labels_b,
    kappa_fn=cohen_kappa,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a kappa statistic — essential at n≈15-25
    held-out labels, where the point estimate alone is misleadingly precise."""
    a = list(labels_a)
    b = list(labels_b)
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples.append(kappa_fn([a[i] for i in idx], [b[i] for i in idx]))
    stats = np.asarray([s for s in samples if not np.isnan(s)])
    if stats.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return (float(lo), float(hi))


# ── Shared summary ────────────────────────────────────────────────────────────


def compute_summary_stats(df: pd.DataFrame) -> dict:
    """
    Computes per-model evaluation summary from the results DataFrame.
    Filters out sentinel rows (faithfulness == -1) before computing stats.
    """
    valid = df[df["faithfulness"] > 0].copy()
    summary: dict = {}

    for model_name, group in valid.groupby("model_name"):
        hall_binary = (group["hallucination"] == "yes").astype(float)
        hall_lo, hall_hi = bootstrap_ci(hall_binary)
        faith_lo, faith_hi = bootstrap_ci(group["faithfulness"])
        reason_lo, reason_hi = bootstrap_ci(group["reasoning_accuracy"])
        summary[model_name] = {
            "faithfulness_mean": round(float(group["faithfulness"].mean()), 2),
            "faithfulness_std": round(float(group["faithfulness"].std()), 2),
            "faithfulness_ci95": (round(faith_lo, 2), round(faith_hi, 2)),
            "reasoning_accuracy_mean": round(float(group["reasoning_accuracy"].mean()), 2),
            "reasoning_accuracy_std": round(float(group["reasoning_accuracy"].std()), 2),
            "reasoning_accuracy_ci95": (round(reason_lo, 2), round(reason_hi, 2)),
            "hallucination_rate_pct": round(float(hall_binary.mean() * 100), 1),
            "hallucination_rate_ci95": (round(hall_lo * 100, 1), round(hall_hi * 100, 1)),
            "n_samples": int(len(group)),
            "n_errors": int((df[df["model_name"] == model_name]["faithfulness"] == -1).sum()),
        }

    return summary


# ── Response scoring with executed answers (P1-1, P0-3, P2-1) ────────────────
# The final answer is the executor's result for the model's own program. The
# model's <answer> tag is kept only as a diagnostic. A program that does not
# parse or execute is an abstention, not an answer.

_EVIDENCE_LINE_RE = re.compile(r"Evidence:\s*(.+?)(?:\n|</thought>|$)", re.IGNORECASE)
_EVIDENCE_ID_RE = re.compile(r"\b((?:table|text)_\d+)\b")


def extract_evidence_ids(response: str) -> list[str] | None:
    """Cited evidence ids. v2: the 'Evidence:' line ('none' → []). v1: keys
    quoted before 'Reasoning Steps'. None when the response cites nothing."""
    text = str(response)
    match = _EVIDENCE_LINE_RE.search(text)
    if match:
        line = match.group(1).strip()
        if line.lower() == "none":
            return []
        return _EVIDENCE_ID_RE.findall(line)
    head = text.split("Reasoning Steps", 1)[0]
    ids = _EVIDENCE_ID_RE.findall(head)
    return ids or None


def evidence_scores(predicted: list[str] | None, gold: list[str]) -> tuple[float | None, float | None]:
    """(precision, recall) of cited ids against gold ids; None when undefined."""
    if predicted is None:
        return None, None
    p, g = set(predicted), set(gold)
    precision = len(p & g) / len(p) if p else None
    recall = len(p & g) / len(g) if g else None
    return precision, recall


def score_response(
    raw_response: str,
    user_prompt: str,
    question_type: str,
    ground_truth: str | None,
    gold_program: str | None,
    gold_evidence: list[str] | None,
    table: list[list[str]] | None,
) -> dict:
    """Deterministic per-item scores. Pure function of its inputs."""
    from src.finqa_executor import execute_program
    from src.generation import is_runaway, truncate_response

    raw = str(raw_response)
    text = truncate_response(raw)
    refused = is_refusal(text)
    program = None if refused else extract_program(text)
    if program is not None and program.strip().lower() == "none":
        program = None
    result = execute_program(program, table) if program else None
    executed = result.as_answer() if result is not None else None
    answered = (not refused) and executed is not None
    tag_answer = extract_final_answer(text)
    unanswerable = question_type != "answerable"

    if unanswerable or ground_truth is None:
        correct = None
        tag_correct = None
        program_correct = None
    else:
        correct = bool(answered and answers_match(str(ground_truth), executed))
        tag_correct = answers_match(str(ground_truth), tag_answer)
        program_correct = programs_match(gold_program, program) if gold_program else None

    tag_exec_disagree = None
    if executed is not None and tag_answer is not None:
        tag_exec_disagree = not answers_match(executed, tag_answer)

    cited = extract_evidence_ids(text)
    ev_p, ev_r = evidence_scores(cited, gold_evidence or []) if not unanswerable else (None, None)
    grounding = grounding_report(text, user_prompt)
    return {
        "response_truncated": text,
        "refused": refused,
        "program": program,
        "program_executed": result.ok if result is not None else False,
        "exec_error": (result.error if result is not None else ("refused" if refused else "no program")),
        "executed_answer": executed,
        "tag_answer": tag_answer,
        "answered": answered,
        "correct": correct,
        "tag_correct": tag_correct,
        "tag_exec_disagree": tag_exec_disagree,
        "program_correct": program_correct,
        "evidence_cited": ",".join(cited) if cited else ("" if cited == [] else None),
        "evidence_precision": ev_p,
        "evidence_recall": ev_r,
        "n_cited_numbers": grounding["n_cited"],
        "n_ungrounded_numbers": grounding["n_ungrounded"],
        "ungrounded_number": grounding["hallucinated"],
        "runaway": is_runaway(raw),
        "format_ok": refused or program is not None,
    }


# ── Evidence–operand consistency (H5, RESULTS_REPORT.md §6) ──────────────────
# Every wrong SFT answer uses numbers that exist somewhere in the context, so
# whole-context grounding cannot see them. These checks compare a program's
# operands with the evidence the model itself cited, and flag a year named in
# the question used as an operand (e.g. add(208, 2014)). Flags only: whether a
# flag triggers abstention is decided on dev (scripts/13_tune_consistency_check.py).

_EVIDENCE_ROW_RE = re.compile(r"^\[((?:table|text)_\d+)\]\s?(.*)$", re.MULTILINE)
_YEAR_RE = re.compile(r"\b(19\d\d|20\d\d)\b")
CONSISTENCY_RULES = ("uncited_operand", "question_year_operand")


def program_number_operands(program: str | None) -> list[float]:
    """Literal numeric operands of a FinQA program (no #refs, const_*, row names
    or trivial constants)."""
    values = []
    for match in _PROGRAM_OP_RE.finditer(str(program or "")):
        for raw in _split_args(match.group(2)):
            raw = raw.strip()
            if raw.startswith("#") or raw.lower().startswith("const_"):
                continue
            value = normalize_number(raw)
            if value is not None and abs(value) not in _TRIVIAL_CONSTANTS:
                values.append(value)
    return values


def evidence_lines(user_prompt: str) -> dict[str, str]:
    """{'table_3': 'row text', 'text_1': 'sentence', …} from an indexed v2 prompt."""
    return {m.group(1): m.group(2) for m in _EVIDENCE_ROW_RE.finditer(str(user_prompt))}


def consistency_flags(response: str, user_prompt: str, question: str | None) -> dict:
    """{'uncited_operand': an operand is in neither the cited lines nor the
    question; 'question_year_operand': an operand equals a year named in the
    question}. All False when there is no program."""
    from src.generation import truncate_response

    text = truncate_response(str(response))
    flags = {rule: False for rule in CONSISTENCY_RULES}
    program = None if is_refusal(text) else extract_program(text)
    operands = program_number_operands(program)
    if not operands:
        return flags
    lines = evidence_lines(user_prompt)
    cited = extract_evidence_ids(text) or []
    allowed = context_number_set(" ".join(lines.get(c, "") for c in cited)) | context_number_set(question or "")
    flags["uncited_operand"] = any(not is_grounded(v, allowed) for v in operands)
    years = {int(y) for y in _YEAR_RE.findall(str(question or ""))}
    flags["question_year_operand"] = any(v == int(v) and int(v) in years for v in operands)
    return flags
