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
cd /workspace/Model_alignment_FinQA

source .venv/bin/activate
#conda activate post-training

# Redirect HF model downloads to the network volume (/workspace) to avoid
# filling the 20GB container disk with the ~16GB Llama-3-8B weights.
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub

# HuggingFace Hub requires HF_TOKEN; read it from .env (stored as HF_API_KEY)
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)

mkdir -p logs results

echo "============================================================"
echo "  Step 1/3 — LLM-as-a-Judge Evaluation"
echo "  100 answerable + 50 unanswerable FinQA prompts × 3 models"
echo "  Judge: Prometheus 2 (local 4-bit)"
echo "============================================================"
python scripts/05_llm_judge_eval.py

echo ""
echo "============================================================"
echo "  Step 2/3 — Deterministic Evaluation (primary metrics)"
echo "  Exact match vs exe_ans + number-grounding hallucination"
echo "============================================================"
python scripts/07_exact_match_eval.py

echo ""
echo "============================================================"
echo "  Step 3/3 — Generate Visualizations"
echo "============================================================"
python scripts/06_visualize_results.py

echo ""
echo "Evaluation Job Finished Successfully!"
echo "Results:"
echo "  logs/eval_${SLURM_JOB_ID}.log"
echo "  results/eval_scores.csv"
echo "  results/exact_match_scores.csv / exact_match_summary.csv"
echo "  results/eval_scores_chart.png / exact_match_chart.png"
echo "  results/training_curves.png"
