#!/usr/bin/env bash
# run_pipeline.sh — the whole pipeline, resumable. Re-run the same command after
# any interruption (pod stop, OOM, lost SSH): finished stages are skipped, and the
# running stage resumes from its last checkpoint / last written item.
#
#   bash scripts/run_pipeline.sh                    # everything
#   FORCE_STAGES="score_test visualize" bash scripts/run_pipeline.sh   # redo stages
#   RUN_JUDGE=1 STOP_POD_AT_END=1 bash scripts/run_pipeline.sh
#   ABSTAIN_MODEL=sft  model whose dev samples choose τ (default sft; TESTING_GUIDE.md §"Reducing hallucination")
#
# Requires: a Hugging Face token (Runpod secret, `hf auth login`, or .env with chmod 600;
# see src/hf_auth.py) and the .venv built from uv.lock.
# Nothing is committed or pushed by this script.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-sqlite:///$ROOT/mlflow.db}"
export MLFLOW_EXPERIMENT_NAME="${MLFLOW_EXPERIMENT_NAME:-finqa-alignment}"
export TOKENIZERS_PARALLELISM=false

PY="${PY:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || { echo "No $PY — run: uv sync --frozen"; exit 1; }

# Hugging Face token, never typed on a command line (src/hf_auth.py):
# HF_TOKEN env (Runpod secret) > `hf auth login` file > HF_TOKEN in .env (mode 600 only).
# A .env token travels through this pipe only: not printed, not in history, not in argv.
if [ -z "${HF_TOKEN:-}" ]; then
  _tok="$("$PY" -m src.hf_auth)" || exit 1
  if [ -n "$_tok" ]; then export HF_TOKEN="$_tok"; fi
  unset _tok
fi

# Pre-registered gate thresholds (fixed before any run; do not tune on results).
SFT_MIN_EOT=0.99        # P2-4 acceptance: >99% of generations end cleanly (<|eot_id|> or the </answer> stop string; see gate_check.py)
SFT_MAX_RUNAWAY=0.01    # P1-3: runaway rate must be ~0
MAX_FALSE_REFUSAL=0.03  # P2-2 guardrail

mkdir -p logs state
for s in ${FORCE_STAGES:-}; do rm -f "state/$s.done" "state/$s.json"; done

stage() {  # stage <name> <command...>
  local name="$1"; shift
  if [ -f "state/$name.done" ]; then echo "── [$name] done, skipping"; return 0; fi
  echo "════ [$name] $(date -u +%FT%TZ) ════"
  "$@" 2>&1 | tee -a "logs/$name.log"
  touch "state/$name.done"
}

# 0. CPU checks before any GPU minute is spent
stage tests             "$PY" -m pytest -q -m "not gpu"
stage prepare_data      "$PY" scripts/00_prepare_data.py
stage gpu_check         "$PY" -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda', ok, torch.version.cuda, torch.cuda.get_device_name(0) if ok else ''); sys.exit(0 if ok else 1)"

# 1. SFT
stage check_special_tokens "$PY" scripts/00_check_special_tokens.py
stage sft               "$PY" scripts/02_run_sft.py
stage merge_sft         "$PY" scripts/03_run_dpo.py --merge-only

# Gate: SFT must stop cleanly before preference sampling (200 dev items, reused later)
stage gen_dev_sft_gate  "$PY" scripts/05_generate_responses.py --split dev --models sft --limit 200
stage score_dev_gate    "$PY" scripts/07_exact_match_eval.py --split dev
stage gate_sft          "$PY" scripts/gate_check.py --split dev --model sft --min-n 200 \
                          --min-eot "$SFT_MIN_EOT" --max-runaway "$SFT_MAX_RUNAWAY" --max-false-refusal "$MAX_FALSE_REFUSAL"

# 2. Preferences + DPO
stage preferences       "$PY" scripts/01_build_preference_pairs.py
stage dpo               "$PY" scripts/03_run_dpo.py
stage merge_dpo         "$PY" scripts/04_merge_adapters.py

# 3. Evaluation (dev for tuning, test for reporting — once per configuration)
stage gen_dev           "$PY" scripts/05_generate_responses.py --split dev --models sft dpo
stage score_dev         "$PY" scripts/07_exact_match_eval.py --split dev
stage tune_consistency  "$PY" scripts/13_tune_consistency_check.py --model "${ABSTAIN_MODEL:-sft}"   # H5, CPU only
if "$PY" -c "import sys,yaml; sys.exit(0 if (yaml.safe_load(open('configs/eval_config.yaml')).get('self_consistency') or {}).get('enabled') else 1)"; then
  stage tune_abstention "$PY" scripts/11_tune_abstention.py --model "${ABSTAIN_MODEL:-sft}"   # H1
elif [[ " ${FORCE_STAGES:-} " == *" tune_abstention "* ]]; then
  echo "WARNING: tune_abstention was forced but self_consistency.enabled is false in configs/eval_config.yaml — H1 skipped, no samples generated."
fi
stage gen_test          "$PY" scripts/05_generate_responses.py --split test
stage score_test        "$PY" scripts/07_exact_match_eval.py --split test
if [ "${RUN_JUDGE:-0}" = "1" ]; then
  stage judge_test      "$PY" scripts/05b_judge_eval.py --split test
fi
stage visualize         "$PY" scripts/06_visualize_results.py --split test

echo "Pipeline complete. Results: results/test/summary.csv, results/test/paired.csv"
echo "MLflow UI:  $PY -m mlflow ui --backend-store-uri $MLFLOW_TRACKING_URI --port 5000"

if [ "${STOP_POD_AT_END:-0}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "Stopping pod $RUNPOD_POD_ID (network volume is kept)."
  runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
fi
