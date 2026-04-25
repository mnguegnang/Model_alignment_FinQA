#!/bin/bash
#SBATCH --job-name=eval_finqa                  # Name of the job
#SBATCH --output=logs/eval_%j.log              # Save stdout (with job ID %j)
#SBATCH --error=logs/eval_error_%j.log         # Save stderr
#SBATCH --gres=gpu:1                           # 1 GPU — models evaluated sequentially
#SBATCH --cpus-per-task=8                      # 8 CPU cores for data loading
#SBATCH --mem=32G                              # 32GB RAM (covers CPU-side model loading)
#SBATCH --time=04:00:00                        # 4-hour limit (100 prompts × 3 models + judge API)

echo "Starting Evaluation Job on Node: $HOSTNAME"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

# UPDATE: set this to your project root on the cluster
cd /home/nguegnang/Documents/Industrial_projects/FMAP-projet/model-alignment-finance

source ~/miniconda3/bin/activate
conda activate post-training

mkdir -p logs results

echo "============================================================"
echo "  Step 1/2 — LLM-as-a-Judge Evaluation"
echo "  100 FinQA test prompts × 3 models (Base / SFT / SFT+DPO)"
echo "  Judge: Llama-3.3-70B via Groq"
echo "============================================================"
python scripts/05_llm_judge_eval.py

echo ""
echo "============================================================"
echo "  Step 2/2 — Generate Visualizations"
echo "============================================================"
python scripts/06_visualize_results.py

echo ""
echo "Evaluation Job Finished Successfully!"
echo "Results:"
echo "  logs/eval_${SLURM_JOB_ID}.log"
echo "  results/eval_scores.csv"
echo "  results/eval_scores_chart.png"
echo "  results/training_curves.png"
