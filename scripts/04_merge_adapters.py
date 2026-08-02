# scripts/04_merge_adapters.py
"""
Two operations:
  1. Merge DPO LoRA weights into the base model (locally) → standalone float16 model
  2. Push the LoRA adapter only (~150MB) to HF Hub — not the 16GB merged model

Why push adapter-only:
  - Standard industry practice (Zephyr, Mistral fine-tunes all do this)
  - 150MB upload vs 16GB; loads via PeftModel.from_pretrained in 2 lines
  - Merged model is available locally for inference benchmarks

Memory requirement for merge:
  - device_map="cpu": needs ~32GB RAM (safe on any ML workstation)
  - device_map="cuda": needs ~16GB VRAM (A100/H100; faster)
  Defaults to CPU for maximum compatibility.
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
import sys
import yaml
import torch
from pathlib import Path
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from huggingface_hub import HfApi

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.data_formatting import apply_llama3_chat_template


def main():
    load_dotenv()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
    if not hf_token:
        raise EnvironmentError("HF_TOKEN or HF_API_KEY not set in .env — required to push to HF Hub.")

    with open("configs/eval_config.yaml") as f:
        config = yaml.safe_load(f)

    dpo_cfg = config["models"]["dpo"]
    merged_path = config["merged_model_path"]
    hf_repo = config["hf_adapter_repo"]

    # ── 1. Tokenizer ──────────────────────────────────────────────────────────
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(dpo_cfg["model_id"])
    tokenizer.pad_token = tokenizer.eos_token
    apply_llama3_chat_template(tokenizer)

    # ── 2. Auto-detect merge device ───────────────────────────────────────────
    # merge_and_unload() requires full float16 weights — incompatible with 4-bit.
    # GPU path: needs ~16GB VRAM (A100 / H100 / RTX 4090).
    # CPU path: needs ~32GB RAM — always available as fallback.
    _MIN_VRAM_GB = 16.0
    if torch.cuda.is_available():
        free_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        use_gpu = free_vram_gb >= _MIN_VRAM_GB
    else:
        use_gpu = False

    if use_gpu:
        device_map = "cuda"
        print(
            f"GPU detected ({torch.cuda.get_device_name(0)}, "
            f"{free_vram_gb:.1f} GB VRAM) — loading model to GPU for faster merge."
        )
    else:
        device_map = "cpu"
        reason = (
            f"GPU VRAM {free_vram_gb:.1f} GB < {_MIN_VRAM_GB} GB required"
            if torch.cuda.is_available()
            else "no GPU detected"
        )
        print(f"Using CPU for merge ({reason}). Requires ~32 GB RAM — this will be slow.")

    print(f"Loading base model '{dpo_cfg['model_id']}' in float16...")
    base_model = AutoModelForCausalLM.from_pretrained(
        dpo_cfg["model_id"],
        torch_dtype=torch.float16,
        device_map=device_map,
    )

    # ── 3. Load DPO adapter and merge ─────────────────────────────────────────
    print(f"Loading DPO adapter from '{dpo_cfg['adapter_path']}'...")
    peft_model = PeftModel.from_pretrained(base_model, dpo_cfg["adapter_path"])

    print("Merging LoRA weights into base model (merge_and_unload)...")
    merged_model = peft_model.merge_and_unload()

    # ── 4. Save merged model locally ──────────────────────────────────────────
    Path(merged_path).mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to '{merged_path}'...")
    merged_model.save_pretrained(merged_path, safe_serialization=True)
    tokenizer.save_pretrained(merged_path)
    print(f"Merged standalone model saved to {merged_path}")

    # Free memory before push
    del merged_model, peft_model, base_model
    torch.cuda.empty_cache()

    # ── 5. Push adapter folder to HF Hub (not the merged model) ──────────────
    print(f"\nPushing LoRA adapter to HF Hub: {hf_repo}")
    api = HfApi(token=hf_token)

    print(f"Creating repo '{hf_repo}' (no-op if it already exists)...")
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)

    print(f"Uploading adapter folder '{dpo_cfg['adapter_path']}'...")
    api.upload_folder(
        folder_path=dpo_cfg["adapter_path"],
        repo_id=hf_repo,
        token=hf_token,
        commit_message="Upload DPO LoRA adapter — llama3-8b-finqa-aligned",
    )

    print("Uploading tokenizer...")
    tokenizer.push_to_hub(hf_repo, token=hf_token)

    print(f"\nDone. Adapter live at: https://huggingface.co/{hf_repo}")
    print(
        "NOTE: the DPO adapter is trained on top of the SFT-MERGED model "
        f"('{dpo_cfg['model_id']}'), not the raw Meta-Llama-3-8B base.\n"
        f"Load with:\n  PeftModel.from_pretrained(<sft_merged_model>, '{hf_repo}')"
    )


if __name__ == "__main__":
    main()
