# scripts/03_run_dpo.py
"""
DPO alignment on top of the SFT policy.

Reference-model correctness (Rafailov et al. 2023, §4): pi_ref must be the
*SFT policy*. With TRL, passing a PeftModel (base + SFT adapter) and
ref_model=None computes reference log-probs by DISABLING the adapter — i.e.
the KL anchor silently becomes the raw base model, regularising away from the
SFT formatting. The fix (per TRL PEFT docs): merge the SFT adapter into the
base model first, then train a FRESH LoRA adapter on the merged model. With
ref_model=None, TRL's adapter-disabled reference is then exactly the merged
SFT policy — correct.

The merge step needs full-precision weights (~16GB); it runs automatically
when the merged model is missing (single-process only). Under torchrun, run
`python scripts/03_run_dpo.py --merge-only` once first.

The final DPO adapter therefore applies on top of the MERGED SFT model
(models/llama3-8b-finqa-sft-merged), not the raw Meta-Llama-3-8B base.
"""
import os
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import yaml
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, TaskType
from trl import DPOTrainer, DPOConfig


def ensure_sft_merged(config: dict) -> str:
    """
    Merge the SFT adapter into the base model (bf16) if not already done.
    Returns the merged model path. Requires ~16GB VRAM or ~32GB RAM.
    """
    merged_path = config["sft_merged_path"]
    if os.path.isfile(os.path.join(merged_path, "config.json")):
        print(f"SFT-merged model already exists: {merged_path}")
        return merged_path

    print(f"Merging SFT adapter into base model → {merged_path}")
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model_id"],
        torch_dtype=torch.bfloat16,
        device_map=device_map,
    )
    peft_model = PeftModel.from_pretrained(base, config["sft_adapter_path"])
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_path, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(config["base_model_id"])
    tokenizer.save_pretrained(merged_path)

    del merged, peft_model, base
    torch.cuda.empty_cache()
    print(f"SFT-merged model saved to {merged_path}")
    return merged_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true",
                        help="Only merge the SFT adapter into the base model, then exit.")
    args = parser.parse_args()
    # 1. GPU setup — use DDP only when launched via torchrun with multiple GPUs
    num_gpus = torch.cuda.device_count()
    is_distributed = "LOCAL_RANK" in os.environ and num_gpus > 1
    local_rank = int(os.environ.get("LOCAL_RANK", 0)) if is_distributed else 0
    torch.cuda.set_device(local_rank)

    # Only let Process 0 print standard logs to keep the console clean
    if local_rank != 0:
        import transformers
        transformers.utils.logging.set_verbosity_error()

    # 2. Load Configuration
    with open("configs/dpo_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # 2b. Ensure the SFT-merged model exists (the DPO base AND the DPO reference).
    if args.merge_only:
        ensure_sft_merged(config)
        return
    if is_distributed:
        if not os.path.isfile(os.path.join(config["sft_merged_path"], "config.json")):
            raise RuntimeError(
                "SFT-merged model not found. Under torchrun, run the merge once "
                "in a single process first:  python scripts/03_run_dpo.py --merge-only"
            )
    else:
        ensure_sft_merged(config)

    if local_rank == 0:
        if is_distributed:
            print(f"Initializing DPO Training (Distributed Data Parallel) across {num_gpus} GPUs...")
        else:
            print(f"Initializing DPO Training (single GPU: {torch.cuda.get_device_name(0)})...")

    # 3. Load Dataset
    if local_rank == 0:
        print(f"Loading preference data from {config['dataset_path']}...")
    dpo_dataset = load_dataset("json", data_files=config["dataset_path"], split="train")

    # 4. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["sft_merged_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Set Llama-3 chat template (base model doesn't have one, only instruct models do)
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + message['content'] + '<|eot_id|>' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}"
        "{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
        "{% endif %}"
    )
    
    # 5. Format Dataset for DPO using native Chat template
    def format_dpo_data(examples):
        # Process batches: examples is a dict of lists when batched=True
        prompts = []
        for prompt in examples["prompt"]:
            messages = [{"role": "user", "content": prompt}]
            prompt_formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True  # CRITICAL: Primes the model to answer
            )
            prompts.append(prompt_formatted)
        
        # DPOTrainer concatenates prompt + response internally.
        # Responses terminate with <|eot_id|> — the turn terminator the chat
        # template (and SFT) use — NOT <|end_of_text|>; DPO must reinforce
        # emitting the token that generation actually stops on.
        eot = "<|eot_id|>"
        return {
            "prompt": prompts,
            "chosen": [f"{chosen}{eot}" for chosen in examples["chosen"]],
            "rejected": [f"{rejected}{eot}" for rejected in examples["rejected"]],
        }

    # Use reasonable num_proc for stability (4-8 is typically optimal)
    num_workers = min(8, os.cpu_count() // 2)
    if local_rank == 0:
        print(f"Formatting dataset with {num_workers} workers...")
    
    dpo_dataset = dpo_dataset.map(
        format_dpo_data,
        batched=True,               # faster processing
        batch_size=100,             # smaller batches for stability
        num_proc=num_workers,       # parallel but not overwhelming
        desc="Formatting DPO Data"
    )

    # 6. Quantization Setup
    compute_dtype = getattr(torch, config["bnb_4bit_compute_dtype"])
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config["load_in_4bit"],
        bnb_4bit_quant_type=config["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=config["bnb_4bit_use_double_quant"],
    )

    # 7. Load the SFT-MERGED model (not the raw base) — pin to assigned rank
    # in DDP, let HF pick for single GPU
    device_map = {"": local_rank} if is_distributed else "auto"
    model = AutoModelForCausalLM.from_pretrained(
        config["sft_merged_path"],
        quantization_config=bnb_config,
        device_map=device_map,
    )

    # 8. Fresh LoRA adapter for DPO (passed to DPOTrainer as peft_config).
    # With ref_model=None, TRL computes reference log-probs with the adapter
    # disabled → reference = the merged SFT policy, as DPO requires.
    peft_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    # 9. DPO-Specific Training Arguments with GPU optimizations
    training_args = DPOConfig(
        output_dir=config["output_dir"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=float(config["learning_rate"]),
        num_train_epochs=config["num_train_epochs"],
        logging_steps=config["logging_steps"],
        optim=config["optim"],
        bf16=config["bf16"],
        remove_unused_columns=config["remove_unused_columns"],
        beta=config["beta"],
        gradient_checkpointing=config["gradient_checkpointing"],
        ddp_find_unused_parameters=config["ddp_find_unused_parameters"],  # CRITICAL: Prevents DDP hang with LoRA
        # GPU Performance optimizations
        dataloader_num_workers=4,           # Parallel data loading per GPU
        dataloader_pin_memory=True,         # Faster CPU-to-GPU transfer
        dataloader_prefetch_factor=2,       # Prefetch batches for GPU
    )

    # 10. Initialize DPOTrainer
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,         # adapter-disabled model = merged SFT policy (correct pi_ref)
        args=training_args,
        train_dataset=dpo_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # 11. Start Alignment!
    if local_rank == 0:
        mode = f"DDP across {num_gpus} GPUs" if is_distributed else "single GPU"
        print(f"Starting DPO Alignment Training ({mode})...")
    dpo_trainer.train()

    # 12. Save the final aligned model — absolute path ensures save lands on /workspace
    if local_rank == 0:
        project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        final_output_dir = os.path.join(project_root, "models", "dpo_finqa_llama3_aligned_final")

        print(f"Saving final DPO adapter to: {final_output_dir}")
        dpo_trainer.model.save_pretrained(final_output_dir)
        tokenizer.save_pretrained(final_output_dir)

        # Verify weights were actually written
        weight_file = os.path.join(final_output_dir, "adapter_model.safetensors")
        if os.path.isfile(weight_file):
            size_mb = os.path.getsize(weight_file) / 1024 ** 2
            print(f"adapter_model.safetensors saved ({size_mb:.1f} MB) — permanent on /workspace.")
        else:
            raise RuntimeError(f"Save verification FAILED: {weight_file} not found!")

        # Push adapter to HF Hub as permanent off-pod backup
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
        hf_repo  = config.get("hf_hub_repo")
        if hf_token and hf_repo:
            print(f"Pushing DPO adapter to HF Hub: {hf_repo} ...")
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=final_output_dir,
                repo_id=hf_repo,
                token=hf_token,
                commit_message="Upload DPO LoRA adapter — llama3-8b-finqa-aligned",
            )
            print(f"Adapter live at: https://huggingface.co/{hf_repo}")
        else:
            print("HF_TOKEN or hf_hub_repo not set — skipping HF Hub push.")

        print(f"DPO Alignment Complete! Model saved to {final_output_dir}")

if __name__ == "__main__":
    main()
