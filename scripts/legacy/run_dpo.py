import os
import yaml
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from trl import DPOTrainer, DPOConfig

def main():
    # 1. Multi-GPU DDP Setup (The LOCAL_RANK trick)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    # Only let Process 0 print standard logs to keep the console clean
    if local_rank != 0:
        import transformers
        transformers.utils.logging.set_verbosity_error()

    # 2. Load Configuration
    with open("configs/dpo_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    if local_rank == 0:
        print(f"Initializing DPO Training across {torch.cuda.device_count()} GPUs...")

    # 3. Load Dataset
    if local_rank == 0:
        print(f"Loading preference data from {config['dataset_path']}...")
    dpo_dataset = load_dataset("json", data_files=config["dataset_path"], split="train")

    # 4. Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["base_model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 5. Format Dataset for DPO using native Chat template
    def format_dpo_data(example):
        messages = [{"role": "user", "content": example["prompt"]}]
        prompt_formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True  # CRITICAL: Primes the model to answer
        )
        # DPOTrainer concatenates prompt + response internally.
        return {
            "prompt": prompt_formatted,
            "chosen": f"{example['chosen']}{tokenizer.eos_token}",
            "rejected": f"{example['rejected']}{tokenizer.eos_token}",
        }

    dpo_dataset = dpo_dataset.map(format_dpo_data)

    # 6. Quantization Setup
    compute_dtype = getattr(torch, config["bnb_4bit_compute_dtype"])
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config["load_in_4bit"],
        bnb_4bit_quant_type=config["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=config["bnb_4bit_use_double_quant"],
    )

    # 7. Load Base Model STRICTLY to this process'''s assigned GPU
    base_model = AutoModelForCausalLM.from_pretrained(
        config["base_model_id"],
        quantization_config=bnb_config,
        device_map={"" : local_rank}  # CRITICAL DDP FIX
    )

    # 8. Inject SFT Adapter
    if local_rank == 0:
        print(f"Injecting SFT Adapter from {config['sft_adapter_path']}...")
    model = PeftModel.from_pretrained(base_model, config["sft_adapter_path"], is_trainable=True)

    # 9. DPO-Specific Training Arguments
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
    )

    # 10. Initialize DPOTrainer
    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,         # TRL will automatically clone the SFT adapter as ref
        args=training_args,
        train_dataset=dpo_dataset,
        processing_class=tokenizer,
    )

    # 11. Start Alignment!
    if local_rank == 0:
        print("Starting DPO Alignment Training (Distributed Data Parallel)...")
    dpo_trainer.train()

    # 12. Save the final aligned model (Only Rank 0 should save to prevent file corruption)
    if local_rank == 0:
        dpo_trainer.model.save_pretrained(config["final_output_dir"])
        tokenizer.save_pretrained(config["final_output_dir"])
        print(f"DPO Alignment Complete! Model saved to {config['final_output_dir']}")

if __name__ == "__main__":
    main()
