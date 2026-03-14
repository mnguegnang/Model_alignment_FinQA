# To add the add the project root to the sys.path for imports
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import random
import pandas as pd
import re
import multiprocessing as mp
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

# Utility function to generate a single triplet (question, answer, explanation)
from src.utils import generate_single_triplet 

NUM_SAMPLES = 1800 #1800
GPUS_AVAILABLE = torch.cuda.device_count()
print(f"Number of GPUs avalaible: {GPUS_AVAILABLE}")

# -------------------------------------------------------------------
# 1. The Worker Function (Runs entirely on a single dedicated GPU)
# -------------------------------------------------------------------
def generate_chunk_on_gpu(worker_args):
    gpu_id, samples_to_generate = worker_args
    
    # Force this process to only see and use its assigned GPU
    device = f"cuda:{gpu_id}"
    model_id = "HuggingFaceH4/zephyr-7b-beta"
    
    print(f"[Worker {gpu_id}] Loading model in bfloat16 ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # Optimization: device_map={"": device} forces the entire model onto one specific GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16, # Using 'dtype' instead of 'torch_dtype' to silence the deprecation warning
        device_map={"": device}     
    )
    

    #generator = pipeline(
    #    "text-generation",
     #   model=model,
      #  tokenizer=tokenizer,
        #max_new_tokens=1024,
        #temperature=0.7,
        #do_sample=True,
       # return_full_text=False
    #)

    # Set model to evaluation mode (good practice for inference)
    model.eval()
    
    print(f"[Worker {gpu_id}] Pipeline ready. Generating {samples_to_generate} samples...")
    
    dataset = []
    consecutive_fails = 0
    
    # We use a localized tqdm progress bar for this specific worker
    pbar = tqdm(total=samples_to_generate, desc=f"GPU {gpu_id} Progress", position=gpu_id)
    
    while len(dataset) < samples_to_generate:
        if consecutive_fails >= 10:
            print(f"[Worker {gpu_id}] Aborting: Too many consecutive failures.")
            break
            
        is_math = random.random() < 0.5
        
        # --- Prompt Logic ---
        # Passing the pipeline objects into our utility function
        data = generate_single_triplet(model, tokenizer, device, is_math=is_math)

        if data is not None:
            dataset.append(data)
            pbar.update(1)
            consecutive_fails = 0
        else:
            consecutive_fails += 1    
    pbar.close()
    
    # Cleanup memory on this specific GPU
    del model, tokenizer
    torch.cuda.empty_cache()
    
    return dataset

# -------------------------------------------------------------------
# 2. The Multi-Processing Coordinator (Main Block)
# -------------------------------------------------------------------
def main():
    # 1. Calculate how many samples each GPU should generate
    samples_per_gpu = NUM_SAMPLES // GPUS_AVAILABLE
    remainder = NUM_SAMPLES % GPUS_AVAILABLE
    
    # Create the workload distribution: e.g., [(0, 600), (1, 600), (2, 600)]
    workloads = []
    for i in range(GPUS_AVAILABLE):
        # Add remainder to the last GPU if NUM_SAMPLES doesn't divide perfectly
        chunk_size = samples_per_gpu + (remainder if i == GPUS_AVAILABLE - 1 else 0)
        workloads.append((i, chunk_size))
        
    print(f"Distributing {NUM_SAMPLES} tasks across {GPUS_AVAILABLE} GPUs: {workloads}")
    
    # 2. MUST use 'spawn' to prevent CUDA initialization crashes across processes
    mp.set_start_method('spawn', force=True)
    
    # 3. Spawn 3 isolated Python processes
    all_results = []
    with mp.Pool(processes=GPUS_AVAILABLE) as pool:
        # pool.map automatically waits for all 3 GPUs to finish their 600 chunks
        results = pool.map(generate_chunk_on_gpu, workloads)
        
        # Combine the 3 independent lists into one dataset
        for chunk in results:
            all_results.extend(chunk)
            
    # 4. Save the final payload
    if len(all_results) > 0:
        df = pd.DataFrame(all_results)
        df.to_json(f"finqa_dpo_dataset_local_{NUM_SAMPLES}.jsonl", orient="records", lines=True)
        print(f"\n Successfully generated {len(df)} samples using {GPUS_AVAILABLE} GPUs!")
        print(f"Dataset saved to finqa_dpo_dataset_local_{NUM_SAMPLES}.jsonl")

if __name__ == '__main__':
    main()