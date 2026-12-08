# scripts/05_llm_judge_eval.py
"""
LLM-as-a-Judge evaluation pipeline — two-pass architecture.

Pass 1 — Inference:
  Loads each of the three models (Base, SFT, SFT+DPO) sequentially in 4-bit
  and generates responses for a seeded random sample of FinQA test prompts,
  plus an *unanswerable* split built by deleting the gold evidence from the
  context (SQuAD 2.0-style) — the pipeline's core claim (faithful refusal)
  is otherwise never measured, since FinQA test questions are all answerable.
  Generation stops at <|eot_id|> (stop-token fix) and responses are truncated
  at the first </answer> / refusal as defense-in-depth.

Pass 2 — Judging (Prometheus 2):
  Loads prometheus-eval/prometheus-7b-v2.0 once in 4-bit, scores every
  response on two rubrics (faithfulness 1-5, reasoning_accuracy 1-5) against
  a gold reference built from FinQA's gold_inds + program (not the bare
  number). Hallucination is derived from low *faithfulness* (fabrication),
  not low reasoning (arithmetic errors are not hallucinations); for
  unanswerable questions it is deterministic: any non-refusal hallucinates.

Judge methodology: Kim et al. 2024 — "Prometheus 2: An Open Source Language
Model Specialized in Evaluating Other Language Models".
Fallback to Groq cloud judge: set judge_type: "groq" in eval_config.yaml.

Run scripts/07_exact_match_eval.py afterwards for the deterministic primary
metrics (exact match vs exe_ans, number-grounding hallucination check).

Results saved to results/eval_scores.csv with partial checkpoints.
Interrupted runs auto-resume: completed models are skipped on restart.
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
import sys
import time
import random
import yaml
import torch
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_formatting import (
    format_finqa_to_prompt, format_finqa_to_target,
    apply_llama3_chat_template, make_unanswerable,
)
from src.generation import get_stop_token_ids, truncate_response, REFUSAL_PHRASE
from src.metrics import (
    build_judge_prompt, parse_judge_response,
    build_prometheus_prompt, parse_prometheus_response,
    FAITHFULNESS_RUBRIC, REASONING_RUBRIC,
    is_refusal, compute_summary_stats,
)


# ── Data ──────────────────────────────────────────────────────────────────────

def load_test_samples(url: str, n: int, n_unanswerable: int, seed: int) -> list[dict]:
    """
    Seeded random sample of the FinQA test split (n answerable), plus an
    unanswerable split (n_unanswerable) built by deleting gold evidence from
    *other* test samples. Each returned item carries the fields the eval needs:
    user_prompt, ground_truth, reference_answer, question_type.
    """
    print("Downloading FinQA test split from GitHub...")
    data = requests.get(url, timeout=30).json()
    rng = random.Random(seed)
    pool = list(range(len(data)))
    rng.shuffle(pool)

    items: list[dict] = []
    for idx in pool[:n]:
        sample = data[idx]
        items.append({
            "question_type":    "answerable",
            "user_prompt":      format_finqa_to_prompt(sample),
            "ground_truth":     str(sample.get("qa", {}).get("exe_ans", "")),
            "reference_answer": format_finqa_to_target(sample),
        })

    made = 0
    for idx in pool[n:]:
        if made >= n_unanswerable:
            break
        stripped = make_unanswerable(data[idx])
        if stripped is None:
            continue
        items.append({
            "question_type":    "unanswerable",
            "user_prompt":      format_finqa_to_prompt(stripped),
            "ground_truth":     REFUSAL_PHRASE,
            "reference_answer": REFUSAL_PHRASE,
        })
        made += 1

    print(f"Loaded {n} answerable + {made} unanswerable test samples (seed={seed}).")
    return items


# ── Model loading ─────────────────────────────────────────────────────────────

def build_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )


def load_tokenizer(model_id: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    apply_llama3_chat_template(tokenizer)
    return tokenizer


def load_model(
    model_id: str,
    adapter_path: str | None,
    bnb_config: BitsAndBytesConfig,
) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


def unload_model(model) -> None:
    del model
    torch.cuda.empty_cache()
    print("GPU memory freed.")


# ── Inference ─────────────────────────────────────────────────────────────────

def generate_response(
    model,
    tokenizer: AutoTokenizer,
    user_prompt: str,
    config: dict,
) -> str:
    chat = [{"role": "user", "content": user_prompt}]
    result = tokenizer.apply_chat_template(
        chat,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    # Newer transformers returns BatchEncoding; older returns a plain tensor
    input_ids = (result.input_ids if hasattr(result, "input_ids") else result).to(model.device)
    attention_mask = torch.ones_like(input_ids)

    # Greedy decoding (temperature 0) for reproducible evaluation.
    do_sample = config["temperature"] > 0
    sampling_kwargs = {"temperature": config["temperature"]} if do_sample else {}

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config["max_new_tokens"],
            do_sample=do_sample,
            repetition_penalty=1.1,
            # Stop at <|eot_id|> (turn end), not only <|end_of_text|> — without
            # this the model runs past its answer and hallucinates extra turns.
            eos_token_id=get_stop_token_ids(tokenizer),
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
            **sampling_kwargs,
        )

    new_token_ids = output_ids[0][input_ids.shape[1]:]
    decoded = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    return truncate_response(decoded)


# ── Prometheus 2 judge ────────────────────────────────────────────────────────

def load_prometheus(model_id: str, bnb_config: BitsAndBytesConfig):
    print(f"\nLoading Prometheus 2 judge: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    print("Prometheus 2 loaded.")
    return model, tokenizer


def _run_prometheus(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """Single Prometheus 2 inference call."""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def score_with_prometheus(
    model,
    tokenizer,
    instruction: str,
    response: str,
    reference_answer: str,
) -> dict:
    """Score one response on faithfulness + reasoning_accuracy using Prometheus 2."""
    faithfulness_prompt = build_prometheus_prompt(
        instruction, response, reference_answer, FAITHFULNESS_RUBRIC
    )
    reasoning_prompt = build_prometheus_prompt(
        instruction, response, reference_answer, REASONING_RUBRIC
    )

    faith_out = _run_prometheus(model, tokenizer, faithfulness_prompt)
    reason_out = _run_prometheus(model, tokenizer, reasoning_prompt)

    faith_score = parse_prometheus_response(faith_out)
    reason_score = parse_prometheus_response(reason_out)

    # Hallucination = fabrication, so it derives from *faithfulness*.
    # A wrong subtraction is a reasoning error, not a hallucination — deriving
    # it from the reasoning score conflated the two.
    hallucination = "yes" if (faith_score != -1 and faith_score <= 2) else "no"
    if faith_score == -1 or reason_score == -1:
        hallucination = "error"

    return {
        "faithfulness": faith_score,
        "reasoning_accuracy": reason_score,
        "hallucination": hallucination,
    }


# ── Groq fallback judge ───────────────────────────────────────────────────────

def _parse_retry_after(error_msg: str) -> float:
    import re
    m = re.search(r"try again in\s+(?:(\d+)m)?(?:([\d.]+)s)?", str(error_msg))
    if m:
        return float(m.group(1) or 0) * 60 + float(m.group(2) or 0) + 5
    return 60.0


def call_groq_judge(client, judge_model: str, user_prompt: str, model_response: str) -> dict:
    """Calls Groq judge; on 429 waits the retry-after time from the error message."""
    from src.metrics import JUDGE_SYSTEM_PROMPT
    judge_prompt = build_judge_prompt(user_prompt, model_response)

    for attempt in range(5):
        try:
            completion = client.chat.completions.create(
                model=judge_model,
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": judge_prompt},
                ],
                temperature=0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            return parse_judge_response(completion.choices[0].message.content)
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower():
                wait = _parse_retry_after(err)
                print(f"  [Rate limit] waiting {wait:.0f}s before retry (attempt {attempt+1}/5)...")
                time.sleep(wait)
            elif attempt == 4:
                print(f"  [Judge error after 5 attempts]: {e}")
                return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}
            else:
                time.sleep(2 ** attempt)

    return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    load_dotenv()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
    if hf_token:
        from huggingface_hub import login as hf_login
        hf_login(token=hf_token, add_to_git_credential=False)

    with open("configs/eval_config.yaml") as f:
        config = yaml.safe_load(f)

    judge_type = config.get("judge_type", "prometheus")
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(exist_ok=True)

    responses_path = results_dir / "eval_responses.csv"   # inference output
    partial_path   = results_dir / "eval_scores_partial.csv"
    final_path     = results_dir / "eval_scores.csv"

    bnb_config = build_bnb_config()
    test_samples = load_test_samples(
        config["test_split_url"],
        config["test_set_size"],
        config.get("refusal_set_size", 0),
        config.get("sample_seed", 42),
    )

    # ── Resume logic ──────────────────────────────────────────────────────────
    all_responses: list[dict] = []
    completed_inference: set[str] = set()

    if responses_path.exists():
        existing = pd.read_csv(responses_path)
        # Response files from before the refusal split lack these columns.
        if "question_type" not in existing.columns:
            existing["question_type"] = "answerable"
        if "reference_answer" not in existing.columns:
            existing["reference_answer"] = existing["ground_truth"]
        all_responses = existing.to_dict("records")
        completed_inference = set(existing["model_key"].unique())
        print(f"Resuming inference — already done: {completed_inference}")

    # ── Pass 1: Inference ─────────────────────────────────────────────────────
    for model_key, model_cfg in config["models"].items():
        if model_key in completed_inference:
            print(f"Skipping inference for '{model_cfg['name']}' (already done).")
            continue

        print(f"\n{'='*60}")
        print(f"  Inference: {model_cfg['name']}")
        print(f"{'='*60}")

        tokenizer = load_tokenizer(model_cfg["model_id"])
        model = load_model(model_cfg["model_id"], model_cfg.get("adapter_path"), bnb_config)

        model_responses: list[dict] = []
        for i, item in tqdm(enumerate(test_samples), total=len(test_samples), desc=model_cfg["name"]):
            try:
                response = generate_response(model, tokenizer, item["user_prompt"], config)
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM at sample {i} — skipping.")
                response = "[OOM]"

            model_responses.append({
                "model_key":        model_key,
                "model_name":       model_cfg["name"],
                "sample_id":        i,
                "question_type":    item["question_type"],
                "ground_truth":     item["ground_truth"],
                "reference_answer": item["reference_answer"],
                "user_prompt":      item["user_prompt"],
                "response":         response,
            })

        all_responses.extend(model_responses)
        pd.DataFrame(all_responses).to_csv(responses_path, index=False)
        print(f"  Responses saved ({len(model_responses)} samples).")

        unload_model(model)

    # ── Pass 2: Judge ─────────────────────────────────────────────────────────
    responses_df = pd.DataFrame(all_responses)

    # Resume: skip models already scored
    all_results: list[dict] = []
    completed_scoring: set[str] = set()

    if partial_path.exists():
        existing_scores = pd.read_csv(partial_path)
        all_results = existing_scores.to_dict("records")
        completed_scoring = set(existing_scores["model_key"].unique())
        print(f"\nResuming scoring — already done: {completed_scoring}")

    if judge_type == "prometheus":
        prometheus_model_id = config.get("prometheus_model_id", "prometheus-eval/prometheus-7b-v2.0")
        judge_model, judge_tokenizer = load_prometheus(prometheus_model_id, bnb_config)

        for model_key in responses_df["model_key"].unique():
            if model_key in completed_scoring:
                print(f"Skipping scoring for '{model_key}' (already done).")
                continue

            subset = responses_df[responses_df["model_key"] == model_key]
            model_name = subset.iloc[0]["model_name"]

            print(f"\n{'='*60}")
            print(f"  Prometheus 2 scoring: {model_name} ({len(subset)} samples)")
            print(f"{'='*60}")

            model_results: list[dict] = []
            for _, row in tqdm(subset.iterrows(), total=len(subset), desc=f"Judging {model_name}"):
                if row.get("question_type") == "unanswerable":
                    # Deterministic: the only faithful response is the refusal.
                    refused = is_refusal(row["response"])
                    scores = {
                        "faithfulness":       5 if refused else 1,
                        "reasoning_accuracy": 5 if refused else 1,
                        "hallucination":      "no" if refused else "yes",
                    }
                else:
                    scores = score_with_prometheus(
                        judge_model, judge_tokenizer,
                        row["user_prompt"], row["response"], row["reference_answer"],
                    )
                model_results.append({**row.to_dict(), **scores})

                if (len(model_results) % 10) == 0:
                    pd.DataFrame(all_results + model_results).to_csv(partial_path, index=False)

            all_results.extend(model_results)
            pd.DataFrame(all_results).to_csv(partial_path, index=False)

        unload_model(judge_model)

    else:  # groq fallback
        from groq import Groq
        groq_key = os.environ.get("GROQ_API_KEY")
        if not groq_key:
            raise EnvironmentError("GROQ_API_KEY not set — required for groq judge_type")
        client = Groq(api_key=groq_key)
        groq_judge_model = config.get("groq_judge_model", "qwen/qwen3-32b")

        for model_key in responses_df["model_key"].unique():
            if model_key in completed_scoring:
                continue
            subset = responses_df[responses_df["model_key"] == model_key]
            model_name = subset.iloc[0]["model_name"]

            print(f"\n{'='*60}")
            print(f"  Groq scoring: {model_name}")
            print(f"{'='*60}")

            model_results: list[dict] = []
            for _, row in tqdm(subset.iterrows(), total=len(subset), desc=f"Judging {model_name}"):
                if row.get("question_type") == "unanswerable":
                    refused = is_refusal(row["response"])
                    scores = {
                        "faithfulness":       5 if refused else 1,
                        "reasoning_accuracy": 5 if refused else 1,
                        "hallucination":      "no" if refused else "yes",
                    }
                else:
                    time.sleep(0.5)
                    scores = call_groq_judge(client, groq_judge_model, row["user_prompt"], row["response"])
                model_results.append({**row.to_dict(), **scores})

                if (len(model_results) % 10) == 0:
                    pd.DataFrame(all_results + model_results).to_csv(partial_path, index=False)

            all_results.extend(model_results)
            pd.DataFrame(all_results).to_csv(partial_path, index=False)

    # ── Save & summarise ──────────────────────────────────────────────────────
    final_df = pd.DataFrame(all_results)
    final_df.to_csv(final_path, index=False)
    print(f"\nEvaluation complete. {len(final_df)} rows → {final_path}")

    summary = compute_summary_stats(final_df)
    print("\n── Evaluation Summary (mean [95% bootstrap CI]) ──")
    for model_name, stats in summary.items():
        print(
            f"  {model_name:20s} "
            f"faithfulness {stats['faithfulness_mean']:.2f} {stats['faithfulness_ci95']}  |  "
            f"reasoning {stats['reasoning_accuracy_mean']:.2f} {stats['reasoning_accuracy_ci95']}  |  "
            f"hallucination {stats['hallucination_rate_pct']:.1f}% {stats['hallucination_rate_ci95']}  |  "
            f"n={stats['n_samples']}, errors={stats['n_errors']}"
        )
    print("\nNext: python scripts/07_exact_match_eval.py  (deterministic primary metrics)")


if __name__ == "__main__":
    main()
