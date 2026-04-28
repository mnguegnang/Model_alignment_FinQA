#!/bin/bash
# run_pipeline.sh — runs DPO → merge → eval → git commit+push sequentially.
# SFT must already be complete (adapter weights present) before calling this.
# Usage: bash scripts/run_pipeline.sh

set -e  # abort on any error

cd /workspace/Model_alignment_FinQA

source .venv/bin/activate

export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs results

# ── Step 1: DPO alignment ──────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Step 1/4 — DPO Alignment Training"
echo "============================================================"
python scripts/03_run_dpo.py 2>&1 | tee logs/dpo_training.log

# Verify DPO adapter saved on /workspace
if [ ! -f "models/dpo_finqa_llama3_aligned_final/adapter_model.safetensors" ]; then
    echo "ERROR: DPO adapter weights not found after training. Aborting."
    exit 1
fi
echo "DPO adapter verified: models/dpo_finqa_llama3_aligned_final/adapter_model.safetensors"

# ── Step 2: Merge DPO adapter → standalone model ──────────────────────────
echo ""
echo "============================================================"
echo "  Step 2/4 — Merge DPO LoRA into base model"
echo "  Saves full merged model + pushes adapter to HF Hub"
echo "============================================================"
python scripts/04_merge_adapters.py 2>&1 | tee logs/merge_adapters.log

# Verify merged model saved
if [ ! -d "models/llama3-8b-finqa-dpo-merged" ]; then
    echo "ERROR: Merged model directory not found. Aborting."
    exit 1
fi
echo "Merged model verified: models/llama3-8b-finqa-dpo-merged/"

# Verify SFT adapter is present for eval (must have been saved by run_sft.sh)
if [ ! -f "models/sft_finqa_llama3_final/adapter_model.safetensors" ]; then
    echo "ERROR: SFT adapter weights not found. Did run_sft.sh complete successfully?"
    exit 1
fi
echo "SFT adapter verified: models/sft_finqa_llama3_final/adapter_model.safetensors"

# ── Step 3: Evaluation ────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Step 3/4 — LLM-as-a-Judge Evaluation (Prometheus 2 local)"
echo "  100 FinQA test prompts × 3 models (Base / SFT / SFT+DPO)"
echo "============================================================"
python scripts/05_llm_judge_eval.py 2>&1 | tee logs/eval_run.log

if [ ! -f "results/eval_scores.csv" ]; then
    echo "ERROR: eval_scores.csv not produced. Aborting pipeline."
    exit 1
fi

echo ""
echo "============================================================"
echo "  Step 3b/4 — Generate Visualizations"
echo "============================================================"
python scripts/06_visualize_results.py 2>&1 | tee -a logs/eval_run.log

# ── Step 4: Git commit and push ───────────────────────────────────────────
echo ""
echo "============================================================"
echo "  Step 4/4 — Git commit and push"
echo "============================================================"

git add \
    scripts/generate_data_RLAIF.py \
    scripts/gen_data_RLAIF.sh \
    scripts/02_run_sft.py \
    scripts/03_run_dpo.py \
    scripts/04_merge_adapters.py \
    scripts/05_llm_judge_eval.py \
    scripts/06_visualize_results.py \
    scripts/run_sft.sh \
    scripts/run_dpo.sh \
    scripts/run_eval.sh \
    scripts/run_pipeline.sh \
    configs/sft_config.yaml \
    configs/dpo_config.yaml \
    configs/eval_config.yaml \
    src/utils.py \
    src/metrics.py \
    Project_notes.md \
    results/eval_scores.csv \
    results/eval_scores_chart.png \
    results/training_curves.png 2>/dev/null || true

git commit -m "$(cat <<'EOF'
Revise 02_run_sft.py, and 03_run_dpo.py. Re-run run_sft.sh and run_dpo.sh.
Complete fine-tuning pipeline: SFT → DPO → merge → Prometheus-2 evaluation

Training revision (single RTX 4090 vs original 3×A100 cluster):
- Reduced per_device_train_batch_size 4→1, gradient_accumulation 4→48 to
  preserve effective batch size of 48 with 1 GPU
- Enabled gradient_checkpointing and paged_adamw_32bit in SFT and DPO
- Added PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to shell scripts

Permanent model saves (02_run_sft.py, 03_run_dpo.py):
- Absolute paths resolve to /workspace (network volume, persists across pods)
- Post-save verification raises RuntimeError if adapter_model.safetensors missing
- HF Hub push after each training run as off-pod backup

Evaluation pipeline (05_llm_judge_eval.py, src/metrics.py):
- Replaced Groq cloud judge (100K token/day limit) with local Prometheus 2 (7B)
- Two-pass architecture: inference pass for all models, then single judge pass
- Prometheus 2 rubrics: faithfulness + reasoning_accuracy (Kim et al. 2024)
- Fixed: HF_HOME→/workspace, HF_TOKEN from .env, PyTorch cu124 reinstall
  (torch.version.cuda was 13.0 causing silent CPU fallback on CUDA 12.4 driver)
- Fixed: apply_chat_template BatchEncoding unwrap, attention_mask in generate()

Pipeline: run_pipeline.sh chains DPO→merge→eval→git push with adapter
verification guards at each step.

)"

git push

echo ""
echo "============================================================"
echo "  Pipeline complete!"
echo "============================================================"
echo "Results:"
echo "  results/eval_scores.csv"
echo "  results/eval_scores_chart.png"
echo "  logs/dpo_training.log"
echo "  logs/merge_adapters.log"
echo "  logs/eval_run.log"
echo "HF Hub:"
echo "  https://huggingface.co/G-Maxime-N/llama3-8b-finqa-sft"
echo "  https://huggingface.co/G-Maxime-N/llama3-8b-finqa-dpo"
