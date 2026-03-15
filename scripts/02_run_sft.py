# scripts/02_run_sft.py
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # to prevent conflict with num_proc
import threading
import time
import yaml
import requests
import torch
from datasets import Dataset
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

    hf_dataset = Dataset.from_list(structured_list)

    def apply_chatml_template(batch):
        # batch["messages"] is a LIST of conversations (because batched=True)
        # We need to apply the template to each conversation individually
        batch["text"] = [
            tokenizer.apply_chat_template(messages, tokenize=False)
            for messages in batch["messages"]
        ]
        return batch

    train_dataset = hf_dataset.map(
        apply_chatml_template,
        batched=True,                 # processes list of examples at once
        batch_size=1000,              # 1000 examples per batch
        num_proc=1,                   # Use 1 process to avoid tokenizer serialization issues
        desc="Applying Chat Template"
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
        bf16=config["bf16"],
        report_to="none",
        dataset_text_field="text",
        max_length=config["max_length"],
        ddp_find_unused_parameters=False # Crucial for LoRA + DDP stability
    )

    trainer = SFTTrainer(
        model=peft_model,
        train_dataset=train_dataset,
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

    # 8. SAVE FINAL ADAPTER
    if local_rank == 0: # Only let the Master GPU save the final files to prevent corruption
        final_save_path = f"{config['output_dir']}_final"
        trainer.save_model(final_save_path)
        print(f"Training complete. Final adapter saved to {final_save_path}")

if __name__ == "__main__":
    main()
