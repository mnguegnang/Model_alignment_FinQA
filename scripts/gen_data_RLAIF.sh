#!/bin/bash
#SBATCH --job-name=rlaif_data            # Name of the job
#SBATCH --output=logs/rlaif_data_%j.log    # Save output (with job ID %j)
#SBATCH --error=logs/rlaif_data_error_%j.log        # Save errors
#SBATCH --gres=gpu:3                         # Request exactly 3 A100 GPUs
#SBATCH --cpus-per-task=24                   # Request 24 CPU cores for fast data processing
#SBATCH --mem=50G                           # Request 50GB RAM 
#SBATCH --time=12:00:00                      # 4 Hours limit (should take much less than thiscddddd)

echo "Starting Multi-GPU SFT Job on Node: $HOSTNAME"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

# Ensure we are always in the project root so relative paths resolve correctly
cd /home/math/nguegnang/model-aligment/model-alignment-finance

# Load the cluster environment
source ~/miniconda3/bin/activate
conda activate post-training

mkdir -p logs

# run code directly as it already parallelizes across multiple GPUs
python scripts/generate_data_RLAIF.py

echo "Multi-GPU Distributed Job Finished Successfully!"