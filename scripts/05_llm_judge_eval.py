# scripts/05_llm_judge_eval.py
"""
LLM-as-a-Judge evaluation pipeline — two-pass architecture.

Pass 1 — Inference:
  Loads each of the three models (Base, SFT, SFT+DPO) sequentially in 4-bit,
  generates responses for 100 FinQA test prompts, then unloads before the next.

Pass 2 — Judging (Prometheus 2):
  Loads prometheus-eval/prometheus-7b-v2.0 once in 4-bit, scores every
  response on two rubrics (faithfulness 1-5, reasoning_accuracy 1-5), derives
  hallucination from low reasoning scores, then unloads.

Judge methodology: Kim et al. 2024 — "Prometheus 2: An Open Source Language
Model Specialized in Evaluating Other Language Models".
Fallback to Groq cloud judge: set judge_type: "groq" in eval_config.yaml.

Results saved to results/eval_scores.csv with partial checkpoints.
Interrupted runs auto-resume: completed models are skipped on restart.
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
import sys
import time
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
from src.data_formatting import format_finqa_to_prompt, apply_llama3_chat_template
from src.metrics import (
    build_judge_prompt, parse_judge_response,
    build_prometheus_prompt, parse_prometheus_response,
    FAITHFULNESS_RUBRIC, REASONING_RUBRIC,
)


# ── Data ──────────────────────────────────────────────────────────────────────

def load_test_samples(url: str, n: int) -> list:
    print(f"Downloading FinQA test split from GitHub...")
    data = requests.get(url, timeout=30).json()
    samples = data[:n]
    print(f"Loaded {len(samples)} test samples.")
    return samples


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

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            do_sample=config["temperature"] > 0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    new_token_ids = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)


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

    # Derive hallucination: reasoning_accuracy <= 2 strongly indicates fabrication
    hallucination = "yes" if (reason_score != -1 and reason_score <= 2) else "no"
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
    test_samples = load_test_samples(config["test_split_url"], config["test_set_size"])

    # ── Resume logic ──────────────────────────────────────────────────────────
    all_responses: list[dict] = []
    completed_inference: set[str] = set()

    if responses_path.exists():
        existing = pd.read_csv(responses_path)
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
        for i, sample in tqdm(enumerate(test_samples), total=len(test_samples), desc=model_cfg["name"]):
            user_prompt   = format_finqa_to_prompt(sample)
            ground_truth  = str(sample.get("qa", {}).get("exe_ans", ""))

            try:
                response = generate_response(model, tokenizer, user_prompt, config)
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM at sample {i} — skipping.")
                response = "[OOM]"

            model_responses.append({
                "model_key":    model_key,
                "model_name":   model_cfg["name"],
                "sample_id":    i,
                "ground_truth": ground_truth,
                "user_prompt":  user_prompt,
                "response":     response,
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
                scores = score_with_prometheus(
                    judge_model, judge_tokenizer,
                    row["user_prompt"], row["response"], row["ground_truth"],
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

    valid = final_df[final_df["faithfulness"] > 0]
    summary = valid.groupby("model_name")[["faithfulness", "reasoning_accuracy"]].mean().round(2)
    hall = (
        valid[valid["hallucination"] == "yes"]
        .groupby("model_name").size()
        .div(valid.groupby("model_name").size())
        .mul(100).round(1)
        .rename("hallucination_rate_%")
    )
    print("\n── Evaluation Summary ──")
    print(pd.concat([summary, hall], axis=1).to_string())


if __name__ == "__main__":
    main()
