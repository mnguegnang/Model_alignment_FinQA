"""
DSPy program for FinQA — the prompt is a *program*, optimised against the
project's deterministic metric instead of being hand-written.

Methodology (https://dspy.ai):
  - Khattab et al. 2023 (DSPy): declare typed Signatures; let an optimiser
    (teleprompter) search instructions + few-shot demonstrations against a
    programmatic metric on a dev set.
  - Opsahl-Ong et al. 2024 (MIPROv2): jointly optimises instructions and demos.
  - The metric below reuses the SAME deterministic scorers as
    scripts/07_exact_match_eval.py (exact match vs FinQA's exe_ans, verbatim
    refusal on unanswerable prompts, number-grounding on the reasoning), so
    every prompt change is scored on exactly what the pipeline reports.

Components:
  FinancialQA        — task signature (context, question → reasoning, answer)
  FinQAProgram       — dspy.Module wrapping ChainOfThought(FinancialQA)
  FaithfulnessJudge  — optional judge signature (DSPy replacement for the
                       Prometheus/Groq judges when a strong LM is configured)
  finqa_metric       — deterministic metric (exact match + refusal + grounding)
  build_dspy_datasets— seeded FinQA train/dev splits incl. unanswerable
                       examples built by deleting the gold evidence
  configure_lm       — LiteLLM-style LM setup (local vLLM server or cloud)
  export_prompt      — writes the optimised instructions + demos to markdown
                       so the non-DSPy pipeline (SFT data, judge prompts) can
                       adopt them
"""

import random

import dspy

from src.data_formatting import format_finqa_context, make_unanswerable
from src.generation import REFUSAL_PHRASE
from src.metrics import (
    answers_match,
    extract_program,
    grounding_report,
    is_refusal,
    programs_match,
)

from src.finqa_data import load_split  # pinned commit + checksum (P0-6)
from src.finqa_executor import execute_program

FINQA_DSL = (
    "A FinQA program: comma-separated steps op(arg1, arg2) with op in add, subtract, multiply, "
    "divide, exp, greater, table_sum, table_average, table_max, table_min; args are numbers copied "
    "from the context, const_k constants (const_100, const_m1 = -1), or #k = result of step k. "
    "Table ops take (row name, none). Example: subtract(5829, 5735), divide(#0, 5735). "
    "Write 'none' when the context is insufficient."
)


# ── Signatures ────────────────────────────────────────────────────────────────


class FinancialQA(dspy.Signature):
    """Answer a financial analysis question using ONLY the provided context.

    Rules:
    - Cite only numbers that appear verbatim in the context; never invent figures.
    - Show the calculation before the final answer.
    - If the context does not contain the information needed, the answer must be
      exactly: "I cannot answer this based on the provided text."
    """

    context: str = dspy.InputField(desc="Excerpt of a financial report, including a linearised table")
    question: str = dspy.InputField(desc="A numerical-reasoning question about the context")
    program: str = dspy.OutputField(desc=FINQA_DSL)
    answer: str = dspy.OutputField(
        desc="The final numeric answer alone (e.g. '94.0' or '-2.04%'), "
        "or the exact refusal sentence when the context is insufficient"
    )


class FaithfulnessJudge(dspy.Signature):
    """Judge whether a model response to a financial question is faithful to the
    provided context. A response hallucinates if it states numbers or facts that
    are not present in the context; arithmetic mistakes alone are NOT hallucination.
    """

    context: str = dspy.InputField()
    question: str = dspy.InputField()
    response: str = dspy.InputField(desc="The model response being judged")
    faithfulness: int = dspy.OutputField(desc="1-5; 5 = every claim grounded in the context")
    hallucinated: bool = dspy.OutputField(desc="True if any number/fact is absent from the context")


# ── Program ───────────────────────────────────────────────────────────────────


class FinQAProgram(dspy.Module):
    """ChainOfThought over FinancialQA — `reasoning` plays the role of the
    pipeline's <thought> block and is grounding-checked by the metric."""

    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(FinancialQA)

    def forward(self, context: str, question: str):
        return self.generate(context=context, question=question)


class DSPyJudge(dspy.Module):
    """Optional LLM judge as a DSPy module (alternative to Prometheus/Groq)."""

    def __init__(self):
        super().__init__()
        self.judge = dspy.ChainOfThought(FaithfulnessJudge)

    def forward(self, context: str, question: str, response: str):
        return self.judge(context=context, question=question, response=response)


# ── Metric ────────────────────────────────────────────────────────────────────

# Graded partial-credit levels. Rationale:
#   - Chen et al. 2021 (FinQA §5) evaluate execution AND program accuracy;
#     scoring both lets the optimiser distinguish a verified derivation from a
#     lucky number, which a binary exact-match metric cannot.
#   - Graded (rather than 0/1) credit gives the search a smoother signal —
#     MIPROv2's Bayesian surrogate (Opsahl-Ong et al. 2024, arXiv:2406.11695)
#     discriminates candidates far better under a dense objective.
#   - The ordering encodes this project's domain asymmetry (README: "a
#     confident wrong answer is worse than no answer"): any fabricated figure
#     caps the score BELOW an over-cautious refusal.
SCORE_FULL = 1.0  # right answer, right program, fully grounded
SCORE_ANSWER_ONLY = 0.7  # right answer via a wrong/unverifiable program
SCORE_PROGRAM_ONLY = 0.5  # right program, arithmetic execution slip
SCORE_FALSE_REFUSAL = 0.3  # refused an answerable question — safe, unhelpful
SCORE_HALLUCINATION = 0.2  # cap applied when ungrounded numbers are cited
SCORE_WRONG = 0.0  # wrong answer and wrong program


def finqa_metric(example, pred, trace=None) -> float:
    """
    Deterministic graded metric — no LLM judge involved.

    Unanswerable questions (asymmetric by design):
      verbatim refusal            → 1.0
      any fabricated answer       → 0.0   (harshest penalty in the metric)

    Answerable questions:
      execution ✓ + program ✓     → 1.0
      execution ✓ + program ✗     → 0.7
      execution ✗ + program ✓     → 0.5
      false refusal               → 0.3   (cautious beats fabricated)
      neither correct             → 0.0
      any ungrounded number cited → capped at 0.2 (below a false refusal)

    Trace mode (optimiser demo bootstrapping) accepts only perfect traces.
    """
    answer = str(getattr(pred, "answer", "") or "").strip()
    reasoning = str(getattr(pred, "reasoning", "") or "")
    program = str(getattr(pred, "program", "") or "").strip()
    # P3-2 / P1-1: the typed `program` field is scored and executed; the
    # answer is the executor's result whenever the program runs.
    executed = execute_program(program, getattr(example, "table", None)).as_answer() if program else None
    if executed is not None:
        answer = executed

    if getattr(example, "question_type", "answerable") == "unanswerable":
        score = 1.0 if is_refusal(answer) else 0.0
        return score >= 1.0 if trace is not None else score

    if is_refusal(answer):
        score = SCORE_FALSE_REFUSAL
        return False if trace is not None else score

    execution_ok = answers_match(str(example.answer), answer)
    program_ok = programs_match(getattr(example, "program", None), program or extract_program(reasoning))

    if execution_ok and program_ok:
        score = SCORE_FULL
    elif execution_ok:
        score = SCORE_ANSWER_ONLY
    elif program_ok:
        score = SCORE_PROGRAM_ONLY
    else:
        score = SCORE_WRONG

    # Fabricated figures cap the score below an honest refusal, regardless of
    # whether the final number happened to come out right.
    if grounding_report(f"<thought>{program}\n{reasoning}</thought>", example.context)["hallucinated"]:
        score = min(score, SCORE_HALLUCINATION)

    return score >= SCORE_FULL if trace is not None else score


# ── Judge calibration (scripts/10_judge_calibration.py) ─────────────────────
# The judge is optimised against HUMAN labels — the one DSPy metric in this
# project whose target is "match the human", not "match exe_ans". Huyen,
# *AI Engineering* ch. 4: evaluate your evaluator before trusting it.


def split_user_prompt(user_prompt: str) -> tuple[str, str]:
    """Splits the stored eval prompt back into (context, question).
    Prompt format (format_finqa_to_prompt): context, then a final
    'Question: ...' line followed by the fixed instruction sentence."""
    text = str(user_prompt)
    marker = "\n\nQuestion:"
    idx = text.rfind(marker)
    if idx == -1:
        return text, ""
    context = text[:idx].strip()
    question = text[idx + len(marker) :].strip()
    instruction = "Analyze step-by-step, then provide the final answer."
    question = question.replace(instruction, "").strip()
    return context, question


def build_judge_examples(rows) -> list[dspy.Example]:
    """
    dspy.Examples for judge calibration from joined (response + human label)
    records — an iterable of dicts/rows with: user_prompt, response,
    human_faithfulness (1-5), human_hallucinated ('yes'/'no').
    """
    examples = []
    for row in rows:
        context, question = split_user_prompt(row["user_prompt"])
        examples.append(
            dspy.Example(
                context=context,
                question=question,
                response=str(row["response"]),
                faithfulness=int(row["human_faithfulness"]),
                hallucinated=str(row["human_hallucinated"]).strip().lower() == "yes",
            ).with_inputs("context", "question", "response")
        )
    return examples


def judge_metric(example, pred, trace=None) -> float:
    """
    Agreement of the judge's verdict with the human label:
      1.0  — hallucination verdict matches AND faithfulness within ±1
      0.5  — hallucination verdict matches, faithfulness off by >1
      0.0  — hallucination verdict wrong (the decision-driving output)
    Trace mode (demo bootstrapping) accepts only perfect agreement.
    """
    try:
        pred_hall = bool(pred.hallucinated)
        pred_faith = int(pred.faithfulness)
    except (TypeError, ValueError, AttributeError):
        return False if trace is not None else 0.0

    if pred_hall != example.hallucinated:
        return False if trace is not None else 0.0
    score = 1.0 if abs(pred_faith - example.faithfulness) <= 1 else 0.5
    return score >= 1.0 if trace is not None else score


# ── Data ──────────────────────────────────────────────────────────────────────


def _to_example(sample: dict, question_type: str, answer: str) -> dspy.Example:
    # `program` carries FinQA's gold reasoning program so the metric can score
    # program accuracy (Chen et al. 2021 §5) alongside execution accuracy.
    # Unanswerable variants have no valid program — the gold behaviour is refusal.
    program = "" if question_type == "unanswerable" else str(sample.get("qa", {}).get("program", "") or "")
    return dspy.Example(
        context=format_finqa_context(sample),
        question=sample.get("qa", {}).get("question", ""),
        answer=answer,
        program=program,
        table=sample.get("table", []),
        question_type=question_type,
    ).with_inputs("context", "question")


def build_examples(
    data: list[dict],
    n: int,
    refusal_fraction: float,
    seed: int,
) -> list[dspy.Example]:
    """
    Seeded sample of FinQA records as dspy.Examples. A `refusal_fraction` slice
    is converted to unanswerable examples (gold evidence deleted, gold answer =
    the verbatim refusal) — mirroring the eval and RLAIF refusal splits.
    """
    # Seeded PRNG for reproducible data sampling; not used for security.
    rng = random.Random(seed)  # nosec B311
    pool = list(range(len(data)))
    rng.shuffle(pool)

    n_refusal = int(n * refusal_fraction)
    examples: list[dspy.Example] = []

    for idx in pool:
        if len(examples) >= n:
            break
        sample = data[idx]
        if n_refusal > 0:
            stripped = make_unanswerable(sample)
            if stripped is not None:
                examples.append(_to_example(stripped, "unanswerable", REFUSAL_PHRASE))
                n_refusal -= 1
                continue
        exe_ans = sample.get("qa", {}).get("exe_ans", None)
        if exe_ans is None:
            continue
        examples.append(_to_example(sample, "answerable", str(exe_ans)))

    rng.shuffle(examples)
    return examples


def build_dspy_datasets(
    n_train: int = 300,
    n_dev: int = 200,
    refusal_fraction: float = 0.3,
    seed: int = 42,
    train_data: list[dict] | None = None,
    dev_data: list[dict] | None = None,
) -> tuple[list[dspy.Example], list[dspy.Example]]:
    """Train examples from the FinQA train split (optimiser search space), dev
    examples from the FinQA DEV split. The test split is never used here: the
    previous version drew 'dev' from test, so prompt selection was tuned on the
    split the reported numbers come from."""
    if train_data is None:
        train_data = load_split("train")
    if dev_data is None:
        dev_data = load_split("dev")
    trainset = build_examples(train_data, n_train, refusal_fraction, seed)
    devset = build_examples(dev_data, n_dev, refusal_fraction, seed + 1)
    return trainset, devset


def build_optimization_pool(
    n: int = 750,
    refusal_fraction: float = 0.3,
    seed: int = 42,
    train_data: list[dict] | None = None,
) -> list[dspy.Example]:
    """
    Cross-validation pool drawn ENTIRELY from the FinQA train split.

    Data hygiene: prompt selection must never touch the FinQA test split, which
    scripts 05/07 report on — otherwise the reported model numbers inherit the
    optimiser's selection bias (Cawley & Talbot 2010, JMLR 11:2079-2107).
    """
    if train_data is None:
        train_data = load_split("train")
    return build_examples(train_data, n, refusal_fraction, seed)


def stratified_folds(examples: list[dspy.Example], k: int, seed: int) -> list[list[int]]:
    """
    k stratified folds of example indices, balanced on question_type so every
    fold contains both answerable and unanswerable items (an all-answerable
    fold would silently stop measuring refusal behaviour).
    """
    # Seeded PRNG for reproducible data sampling; not used for security.
    rng = random.Random(seed)  # nosec B311
    folds: list[list[int]] = [[] for _ in range(k)]
    by_type: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        by_type.setdefault(getattr(ex, "question_type", "answerable"), []).append(i)

    # A single cursor carried ACROSS strata: if each stratum restarted at fold 0,
    # fold 0 would absorb every stratum's remainder (sizes 13/13/12/11/11 for
    # n=60, k=5). Continuing where the previous stratum stopped spreads the
    # remainders evenly, as sklearn's StratifiedKFold does.
    cursor = 0
    for question_type in sorted(by_type):
        indices = by_type[question_type]
        rng.shuffle(indices)
        for idx in indices:
            folds[cursor % k].append(idx)
            cursor += 1

    for fold in folds:
        rng.shuffle(fold)
    return folds


# ── LM configuration & prompt export ─────────────────────────────────────────


def configure_lm(
    model: str,
    api_base: str | None = None,
    api_key: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    num_retries: int = 8,
) -> dspy.LM:
    """
    LiteLLM model strings (https://dspy.ai/learn/programming/language_models/):
      local vLLM serving the project model:
        model="openai/llama3-finqa", api_base="http://localhost:8000/v1", api_key="EMPTY"
      Groq cloud (GROQ_API_KEY read from the environment):
        model="groq/llama-3.3-70b-versatile"
    num_retries: exponential-backoff retries for rate limits — FinQA contexts
    are ~2K tokens each, which saturates Groq's free-tier TPM quickly; without
    retries, throttled calls are scored 0 and corrupt the evaluation.
    """
    kwargs: dict = {"max_tokens": max_tokens, "temperature": temperature, "num_retries": num_retries}
    if api_base:
        kwargs["api_base"] = api_base
        # P1-3: a local vLLM server applies generation_config.json; stop on
        # <|eot_id|> explicitly and at the end of an answer block.
        kwargs["stop"] = ["</answer>", "<|eot_id|>"]
        kwargs["extra_body"] = {"stop_token_ids": [128009]}
    if api_key:
        kwargs["api_key"] = api_key
    lm = dspy.LM(model, **kwargs)
    dspy.configure(lm=lm)
    return lm


def export_prompt(program: dspy.Module, path: str) -> None:
    """
    Human-readable export of the optimised prompt (instructions + bootstrapped
    demos) so the rest of the pipeline — SFT data construction, judge prompts —
    can adopt what the optimiser found without importing DSPy.
    """
    lines = ["# DSPy-optimised FinQA prompt", ""]
    for name, predictor in program.named_predictors():
        signature = predictor.signature
        lines += [
            f"## Predictor: `{name}`",
            "",
            "### Instructions",
            "",
            signature.instructions.strip(),
            "",
            f"### Fields: inputs={list(signature.input_fields)}, " f"outputs={list(signature.output_fields)}",
            "",
            f"### Few-shot demonstrations ({len(predictor.demos)})",
            "",
        ]
        for i, demo in enumerate(predictor.demos, 1):
            demo_dict = demo.toDict() if hasattr(demo, "toDict") else dict(demo)
            lines.append(f"#### Demo {i}")
            for key, value in demo_dict.items():
                if key == "question_type":
                    continue
                text = str(value)
                snippet = text if len(text) <= 1500 else text[:1500] + " …[truncated]"
                lines += [f"**{key}:**", "```", snippet, "```", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
