#!/bin/bash
#SBATCH --job-name=dpo_finqa                  # Name of the job
#SBATCH --output=logs/dpo_training_%j.log     # Save output (with job ID %j)
#SBATCH --error=logs/dpo_error_%j.log         # Save errors
#SBATCH --gres=gpu:1                          # 1 GPU (RunPod RTX 4090)
#SBATCH --cpus-per-task=8                     # CPU cores for data loading
#SBATCH --mem=32G                             # RAM
#SBATCH --time=12:00:00                       # 12 hour limit

echo "Starting DPO Job on Node: $HOSTNAME"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

cd /workspace/Model_alignment_FinQA

source .venv/bin/activate

# Redirect HF model downloads to the network volume to avoid filling the 20 GB container disk
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub

# HuggingFace Hub token (gated model access)
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)

# Reduce VRAM fragmentation — prevents OOM on large logit allocations
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs

python scripts/03_run_dpo.py 2>&1 | tee logs/dpo_training.log

echo "DPO Job Finished Successfully!"
