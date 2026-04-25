# scripts/05_llm_judge_eval.py
"""
LLM-as-a-Judge evaluation pipeline.

Runs 100 FinQA test prompts through three models (Base, SFT, SFT+DPO),
then scores each response with a Groq-hosted Llama-3.3-70B judge on:
  - Faithfulness to Context (1–5)
  - Reasoning Accuracy (1–5)
  - Hallucination detected (yes/no)

Results saved to results/eval_scores.csv with partial checkpoints every 10 samples.
Interrupted runs auto-resume: already-evaluated models are skipped.

Methodology: Zheng et al. (2023) — LLM-as-a-Judge (MT-Bench)
"""
import os
import sys
import time
import yaml
import torch
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
from groq import Groq
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_formatting import format_finqa_to_prompt, apply_llama3_chat_template
from src.metrics import build_judge_prompt, parse_judge_response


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
    input_ids = tokenizer.apply_chat_template(
        chat,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            do_sample=config["temperature"] > 0,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

    new_token_ids = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)


# ── Judge ─────────────────────────────────────────────────────────────────────

def call_judge(
    client: Groq,
    judge_model: str,
    user_prompt: str,
    model_response: str,
) -> dict:
    """Calls Groq judge with exponential backoff on failure."""
    from src.metrics import JUDGE_SYSTEM_PROMPT
    judge_prompt = build_judge_prompt(user_prompt, model_response)

    for attempt in range(3):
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
            if attempt == 2:
                print(f"  [Judge error after 3 attempts]: {e}")
                return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}
            time.sleep(2 ** attempt)

    return {"faithfulness": -1, "reasoning_accuracy": -1, "hallucination": "error"}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    load_dotenv()

    groq_key = os.environ.get("GROQ_API_KEY")
    if not groq_key:
        raise EnvironmentError("GROQ_API_KEY not set in .env")

    with open("configs/eval_config.yaml") as f:
        config = yaml.safe_load(f)

    results_dir = Path(config["results_dir"])
    results_dir.mkdir(exist_ok=True)

    partial_path = results_dir / "eval_scores_partial.csv"
    final_path = results_dir / "eval_scores.csv"

    client = Groq(api_key=groq_key)
    bnb_config = build_bnb_config()

    test_samples = load_test_samples(config["test_split_url"], config["test_set_size"])

    # Resume: load existing partial results, skip already-done models
    all_results: list[dict] = []
    completed_models: set[str] = set()

    if partial_path.exists():
        existing_df = pd.read_csv(partial_path)
        all_results = existing_df.to_dict("records")
        completed_models = set(existing_df["model_key"].unique())
        print(f"Resuming — skipping already-evaluated models: {completed_models}")

    for model_key, model_cfg in config["models"].items():
        if model_key in completed_models:
            print(f"Skipping '{model_cfg['name']}' (already in partial results).")
            continue

        print(f"\n{'='*60}")
        print(f"  Evaluating: {model_cfg['name']}")
        print(f"{'='*60}")

        tokenizer = load_tokenizer(model_cfg["model_id"])
        model = load_model(model_cfg["model_id"], model_cfg.get("adapter_path"), bnb_config)

        model_results: list[dict] = []

        for i, sample in tqdm(
            enumerate(test_samples), total=len(test_samples), desc=model_cfg["name"]
        ):
            user_prompt = format_finqa_to_prompt(sample)
            ground_truth = str(sample.get("qa", {}).get("exe_ans", ""))

            try:
                response = generate_response(model, tokenizer, user_prompt, config)
            except torch.cuda.OutOfMemoryError:
                print(f"  OOM at sample {i} — skipping.")
                response = "[OOM]"

            # Small sleep to stay within Groq's free-tier rate limit (30 RPM)
            time.sleep(0.5)
            scores = call_judge(client, config["judge_model"], user_prompt, response)

            model_results.append(
                {
                    "model_key": model_key,
                    "model_name": model_cfg["name"],
                    "sample_id": i,
                    "ground_truth": ground_truth,
                    "user_prompt": user_prompt[:600],
                    "response": response[:1200],
                    **scores,
                }
            )

            if (i + 1) % 10 == 0:
                pd.DataFrame(all_results + model_results).to_csv(partial_path, index=False)

        all_results.extend(model_results)

        # Save partial after each model completes (crash-safe)
        pd.DataFrame(all_results).to_csv(partial_path, index=False)

        unload_model(model)

    final_df = pd.DataFrame(all_results)
    final_df.to_csv(final_path, index=False)
    print(f"\nEvaluation complete. {len(final_df)} rows → {final_path}")

    # Print summary table
    valid = final_df[final_df["faithfulness"] > 0]
    summary = valid.groupby("model_name")[["faithfulness", "reasoning_accuracy"]].mean().round(2)
    hall = (
        valid[valid["hallucination"] == "yes"]
        .groupby("model_name")
        .size()
        .div(valid.groupby("model_name").size())
        .mul(100)
        .round(1)
        .rename("hallucination_rate_%")
    )
    print("\n── Evaluation Summary ──")
    print(pd.concat([summary, hall], axis=1).to_string())


if __name__ == "__main__":
    main()
