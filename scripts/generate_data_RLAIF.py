"""
RLAIF preference data generation — two-pass architecture.

Pass 1 — Candidate Generation (SFT model):
  Loads the fine-tuned SFT model and generates two candidate responses per
  real FinQA training sample at different temperatures (0.3 and 0.9),
  producing diverse but in-distribution response pairs.

Pass 2 — Pairwise Annotation (Zephyr-7B-β):
  Loads Zephyr-7B-β and uses a pairwise rubric to determine which candidate
  is preferred for each sample. Produces (prompt, chosen, rejected) triples.

Methodology:
  - Tunstall et al. 2023 (Zephyr, §3): pairwise RLAIF on real task prompts
  - Rafailov et al. 2023 (DPO): training signal is a binary preference direction,
    not a scalar — pairwise annotation is the correct format
  - Bai et al. 2022 (Constitutional AI): near-identical pairs are filtered to
    ensure non-trivial preference signal

Using different models for annotation (Zephyr) and evaluation (Prometheus) avoids
the circularity risk identified by Zheng et al. 2023 (MT-Bench, §5).

Output: data/finqa_dpo_dataset_rlaif.jsonl
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
import sys
import json
import random
import re
import requests
import torch
from difflib import SequenceMatcher
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_formatting import format_finqa_to_prompt
from src.metrics import build_zephyr_pairwise_prompt, parse_zephyr_winner

# ── Config ────────────────────────────────────────────────────────────────────
FINQA_TRAIN_URL    = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json"
BASE_MODEL_ID      = "meta-llama/Meta-Llama-3-8B"
SFT_ADAPTER_PATH   = "./models/sft_finqa_llama3_final"
ZEPHYR_MODEL_ID    = "HuggingFaceH4/zephyr-7b-beta"
NUM_SAMPLES        = 1800
OUTPUT_PATH        = "./data/finqa_dpo_dataset_rlaif.jsonl"
SIMILARITY_THRESHOLD = 0.85   # discard pairs more similar than this — Bai et al. 2022
SEED               = 42
MAX_NEW_TOKENS_CANDIDATE = 512
MAX_NEW_TOKENS_ZEPHYR    = 256


# ── Model utilities ───────────────────────────────────────────────────────────

def build_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=False,
    )


def load_sft_model(base_model_id: str, adapter_path: str, bnb_config: BitsAndBytesConfig):
    print(f"\nLoading SFT model: {base_model_id} + {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n'"
        " + message['content'] + '<|eot_id|>' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
        "{% endif %}"
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    print("SFT model loaded.")
    return model, tokenizer


def load_zephyr(model_id: str, bnb_config: BitsAndBytesConfig):
    print(f"\nLoading Zephyr-7B-β annotator: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    print("Zephyr loaded.")
    return model, tokenizer


def unload(model) -> None:
    del model
    torch.cuda.empty_cache()
    print("GPU memory freed.")


# ── Inference helpers ─────────────────────────────────────────────────────────

def generate_candidate(
    model,
    tokenizer: AutoTokenizer,
    prompt: str,
    temperature: float,
    max_new_tokens: int = MAX_NEW_TOKENS_CANDIDATE,
) -> str:
    """Generate one candidate response from the SFT model."""
    chat = [{"role": "user", "content": prompt}]
    result = tokenizer.apply_chat_template(
        chat, add_generation_prompt=True, return_tensors="pt"
    )
    input_ids = (result.input_ids if hasattr(result, "input_ids") else result).to(model.device)
    attention_mask = torch.ones_like(input_ids)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def annotate_with_zephyr(
    model,
    tokenizer: AutoTokenizer,
    finqa_prompt: str,
    response_a: str,
    response_b: str,
) -> str | None:
    """
    Calls Zephyr-7B-β with the pairwise rubric (build_zephyr_pairwise_prompt).
    Returns 'A', 'B', or None on parse failure.
    Greedy decoding for deterministic, reproducible annotation labels.
    """
    content = build_zephyr_pairwise_prompt(finqa_prompt, response_a, response_b)
    messages = [{"role": "user", "content": content}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=3072
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS_ZEPHYR,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return parse_zephyr_winner(text)


def is_too_similar(a: str, b: str, threshold: float = SIMILARITY_THRESHOLD) -> bool:
    """
    Filters near-identical pairs whose preference signal is too weak for DPO.
    Rafailov et al. 2023: DPO gradient ∝ log π(chosen) − log π(rejected);
    when responses are token-similar, this difference is near zero.
    """
    return SequenceMatcher(None, a, b).ratio() > threshold


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    load_dotenv()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
    if hf_token:
        from huggingface_hub import login as hf_login
        hf_login(token=hf_token, add_to_git_credential=False)

    # 1. Sample real FinQA training examples (same distribution as SFT)
    print("Downloading FinQA train split...")
    train_data = requests.get(FINQA_TRAIN_URL, timeout=30).json()
    samples = random.sample(train_data, min(NUM_SAMPLES, len(train_data)))
    print(f"Sampled {len(samples)} real FinQA examples.")

    bnb_config = build_bnb_config()

    # ── Pass 1: Generate candidate pairs with the SFT model ──────────────────
    # Two temperatures per prompt: low (0.3) for conservative response,
    # high (0.9) for diverse/risky response — maximises the chance of a
    # meaningful quality gap for Zephyr to distinguish.
    candidates: list[dict] = []

    sft_model, sft_tokenizer = load_sft_model(BASE_MODEL_ID, SFT_ADAPTER_PATH, bnb_config)

    print(f"\n[Pass 1] Generating candidate pairs for {len(samples)} real FinQA samples...")
    for i, sample in tqdm(enumerate(samples), total=len(samples), desc="Generating"):
        prompt = format_finqa_to_prompt(sample)
        try:
            resp_a = generate_candidate(sft_model, sft_tokenizer, prompt, temperature=0.3)
            resp_b = generate_candidate(sft_model, sft_tokenizer, prompt, temperature=0.9)
            candidates.append({"prompt": prompt, "response_a": resp_a, "response_b": resp_b})
        except torch.cuda.OutOfMemoryError:
            print(f"  OOM at sample {i} — skipping.")

    unload(sft_model)
    print(f"Generated {len(candidates)} candidate pairs.")

    # ── Pass 2: Pairwise annotation with Zephyr-7B-β ─────────────────────────
    zephyr_model, zephyr_tokenizer = load_zephyr(ZEPHYR_MODEL_ID, bnb_config)

    dataset: list[dict] = []
    skipped_similar = 0
    skipped_parse   = 0

    print(f"\n[Pass 2] Annotating {len(candidates)} pairs with Zephyr-7B-β...")
    for item in tqdm(candidates, desc="Annotating"):
        # Cheap pre-filter: discard near-identical pairs before calling Zephyr
        if is_too_similar(item["response_a"], item["response_b"]):
            skipped_similar += 1
            continue

        winner = annotate_with_zephyr(
            zephyr_model, zephyr_tokenizer,
            item["prompt"], item["response_a"], item["response_b"],
        )

        if winner is None:
            skipped_parse += 1
            continue

        chosen   = item["response_a"] if winner == "A" else item["response_b"]
        rejected = item["response_b"] if winner == "A" else item["response_a"]

        dataset.append({"prompt": item["prompt"], "chosen": chosen, "rejected": rejected})

    unload(zephyr_model)

    # ── Save ──────────────────────────────────────────────────────────────────
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for row in dataset:
            f.write(json.dumps(row) + "\n")

    print(f"\nSaved {len(dataset)} preference pairs → {output_path}")
    print(f"  Skipped (too similar):  {skipped_similar}")
    print(f"  Skipped (parse failure): {skipped_parse}")


if __name__ == "__main__":
    main()
