#!/bin/bash
# gen_data_RLAIF.sh — RLAIF preference data generation (RunPod single-GPU).
#
# Two-pass pipeline:
#   Pass 1: SFT model generates two candidates per real FinQA train sample
#   Pass 2: Zephyr-7B-β annotates each pair with a pairwise rubric
#
# Output: data/finqa_dpo_dataset_rlaif.jsonl
# Usage:  bash scripts/gen_data_RLAIF.sh

set -e

cd /workspace/Model_alignment_FinQA

source .venv/bin/activate

export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs data

echo "============================================================"
echo "  RLAIF Preference Data Generation"
echo "  SFT candidates → Zephyr-7B-β pairwise annotation"
echo "============================================================"

python scripts/generate_data_RLAIF.py 2>&1 | tee logs/rlaif_data.log

if [ ! -f "data/finqa_dpo_dataset_rlaif.jsonl" ]; then
    echo "ERROR: output file not found. Check logs/rlaif_data.log."
    exit 1
fi

echo ""
echo "Done. Dataset: data/finqa_dpo_dataset_rlaif.jsonl"
echo "Line count: $(wc -l < data/finqa_dpo_dataset_rlaif.jsonl)"
