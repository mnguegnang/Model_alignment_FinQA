#!/bin/bash
#SBATCH --job-name=sft_finqa_full            # Name of the job
#SBATCH --output=logs/sft_training_%j.log    # Save output (with job ID %j)
#SBATCH --error=logs/sft_error_%j.log        # Save errors
#SBATCH --gres=gpu:3                         # Request exactly 3 A100 GPUs
#SBATCH --cpus-per-task=24                   # Request 24 CPU cores for fast data processing
#SBATCH --mem=50G                           # Request 100GB RAM to comfortably hold the dataset
#SBATCH --time=12:00:00                      # 4 Hours limit (should take much less than thiscddddd)

echo "Starting Multi-GPU SFT Job on Node: $HOSTNAME"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

# Ensure we are always in the project root so relative paths resolve correctly
cd /home/math/nguegnang/model-aligment/model-alignment-finance

# Load the cluster environment
source ~/miniconda3/bin/activate
conda activate post-training

mkdir -p logs

# Launch the distributed training using torchrun
# --nproc_per_node=3 tells PyTorch we have 3 GPUs to utilize
torchrun --nproc_per_node=3 scripts/02_run_sft.py

echo "Multi-GPU Distributed Job Finished Successfully!"