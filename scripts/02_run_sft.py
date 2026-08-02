# scripts/02_run_sft.py
import os
# Pin HF downloads to the network volume regardless of how the script is invoked.
# Container disk on RunPod is ~20 GB; Llama-3-8B alone is 16 GB in bfloat16.
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # to prevent conflict with num_proc
import threading
import time
import yaml
import requests
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# ==========================================
# MODULE: Data Formatting
# ==========================================
def format_finqa_github_to_chat(example):
    """Maps a single FinQA raw dictionary to a ChatML structured dictionary."""
    pre_text = " ".join(example.get('pre_text', []))
    post_text = " ".join(example.get('post_text', []))
    table_rows = [" | ".join(str(cell) for cell in row) for row in example.get('table', [])]
    table_text = "\n".join(table_rows)
    context = f"Financial Context:\n{pre_text}\n\nTable:\n{table_text}\n\n{post_text}"

    qa_block = example['qa']
    question = qa_block['question']
    supporting_facts = qa_block.get('gold_inds', {})
    reasoning_program = qa_block.get('program', 'No program provided')
    thought_process = f"Supporting Facts: {supporting_facts}\nReasoning Steps: {reasoning_program}"
    final_answer = str(qa_block.get('exe_ans', 'Unknown'))

    user_msg = f"{context}\n\nQuestion: {question}\nAnalyze step-by-step, then provide the final answer."
    assistant_msg = f"<thought>\n{thought_process}\n</thought>\n<answer>\n{final_answer}\n</answer>"

    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg}
        ]
    }


def to_prompt_completion(structured, tokenizer):
    """
    Converts a {'messages': [user, assistant]} example to TRL's
    prompt-completion format so the loss is computed on the completion only —
    training on the long financial context dilutes the gradient signal with
    tokens the model never has to produce.
    The completion ends with <|eot_id|>: the turn terminator generation stops on.
    """
    user_msg, assistant_msg = structured["messages"]
    prompt = tokenizer.apply_chat_template(
        [user_msg], tokenize=False, add_generation_prompt=True
    )
    return {"prompt": prompt, "completion": assistant_msg["content"] + "<|eot_id|>"}

# ==========================================
# MAIN EXECUTION
# ==========================================
def main():
    # Detect if running in Multi-GPU DDP mode via torchrun
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        print("Initializing Multi-GPU SFT Production Pipeline...")

    # 1. LOAD CONFIGURATION
    with open("configs/sft_config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # 2. LOAD TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"])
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

    # 3. LOAD MODEL (MULTI-GPU SAFE)
    # We bind each Python process strictly to its assigned GPU
    device_mapping = {"": local_rank}
    
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name_or_path"],
        dtype=torch.bfloat16,
        device_map=device_mapping
    )

    # 4. APPLY LoRA
    peft_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    peft_model = get_peft_model(model, peft_config)
    
    if local_rank == 0:
        peft_model.print_trainable_parameters()

    # 5. DATA PIPELINE (FULL DATASET)
    if local_rank == 0:
        print("Downloading and Formatting ENTIRE FinQA Dataset (train)...")
        
    raw_data = requests.get("https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/train.json").json()
    
    # Process the entire dataset using our modular function
    structured_list = [format_finqa_github_to_chat(example) for example in raw_data]

    # 5% holdout for validation — enables overfitting detection during SFT.
    # Gao et al. 2022 show that an overfit SFT init degrades the DPO reference model.
    train_list, val_list = train_test_split(structured_list, test_size=0.05, random_state=42)
    if local_rank == 0:
        print(f"Train: {len(train_list)} examples | Val: {len(val_list)} examples")

    # Prompt-completion format → TRL masks the prompt and computes the loss on
    # the completion only (completion_only_loss=True below).
    train_dataset = Dataset.from_list(
        [to_prompt_completion(ex, tokenizer) for ex in train_list]
    )
    val_dataset = Dataset.from_list(
        [to_prompt_completion(ex, tokenizer) for ex in val_list]
    )

    # 6. INITIALIZE SFT TRAINER
    training_args = SFTConfig(
        output_dir=config["output_dir"],
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=float(config["learning_rate"]),
        lr_scheduler_type=config["lr_scheduler_type"],
        warmup_ratio=config["warmup_ratio"],
        logging_steps=config["logging_steps"],
        save_strategy=config["save_strategy"],
        # Validation re-enabled: the 5% holdout exists to detect SFT
        # overfitting (an overfit SFT init degrades the DPO reference).
        # prediction_loss_only avoids the logits.float() OOM that motivated
        # disabling eval — only the scalar loss is gathered.
        eval_strategy=config.get("eval_strategy", "epoch"),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 1),
        prediction_loss_only=True,
        bf16=config["bf16"],
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=config.get("optim", "paged_adamw_32bit"),
        report_to="none",
        completion_only_loss=True,   # mask prompt tokens; loss on completion only
        max_length=config["max_length"],
        ddp_find_unused_parameters=False
    )

    trainer = SFTTrainer(
        model=peft_model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        args=training_args,
    )

    # 7. EXECUTE TRAINING
    if local_rank == 0:
        print("Starting Distributed Training Loop...")

    # Heartbeat: print a status message every 10 minutes (rank 0 only)
    stop_heartbeat = threading.Event()
    def heartbeat():
        start = time.time()
        while not stop_heartbeat.wait(timeout=600):  # 600s = 10 min
            elapsed = int(time.time() - start)
            print(f"[Heartbeat] Job is running... elapsed: {elapsed // 60}m {elapsed % 60}s", flush=True)
    if local_rank == 0:
        hb_thread = threading.Thread(target=heartbeat, daemon=True)
        hb_thread.start()

    trainer.train()

    if local_rank == 0:
        stop_heartbeat.set()

    # 8. SAVE FINAL ADAPTER — absolute path ensures save lands on /workspace (network volume)
    if local_rank == 0:
        project_root = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
        final_save_path = os.path.join(project_root, "models", "sft_finqa_llama3_final")

        print(f"Saving final SFT adapter to: {final_save_path}")
        trainer.save_model(final_save_path)
        tokenizer.save_pretrained(final_save_path)

        # Verify weights were actually written
        weight_file = os.path.join(final_save_path, "adapter_model.safetensors")
        if os.path.isfile(weight_file):
            size_mb = os.path.getsize(weight_file) / 1024 ** 2
            print(f"adapter_model.safetensors saved ({size_mb:.1f} MB) — permanent on /workspace.")
        else:
            raise RuntimeError(f"Save verification FAILED: {weight_file} not found!")

        # Push adapter to HF Hub as permanent off-pod backup
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
        hf_repo  = config.get("hf_hub_repo")
        if hf_token and hf_repo:
            print(f"Pushing SFT adapter to HF Hub: {hf_repo} ...")
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=final_save_path,
                repo_id=hf_repo,
                token=hf_token,
                commit_message="Upload SFT LoRA adapter — llama3-8b-finqa-sft",
            )
            print(f"Adapter live at: https://huggingface.co/{hf_repo}")
        else:
            print("HF_TOKEN or hf_hub_repo not set — skipping HF Hub push.")

        print("Training complete.")

if __name__ == "__main__":
    main()
