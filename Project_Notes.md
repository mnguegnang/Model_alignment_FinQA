# Project Notes — Financial Model Alignment (FMAP)

**Blueprint Reference:** Internal PI spec — LLM post-training pipeline for financial QA alignment  
**Base Model:** `meta-llama/Meta-Llama-3-8B`  
**Dataset:** FinQA (Zheng et al., 2021) + synthetic RLAIF preference data via Zephyr-7B-β  
**Maintained by:** G-Maxime-N  

---

## Project Audit — Current Status (2026-04-25)

### Completed Stages (Phases 1–3)

| Stage | Script | Status | Key Artifacts |
|---|---|---|---|
| Preference Data Generation | `01_generate_preference_data.py` + `generate_data_RLAIF.py` | ✅ Done | `data/finqa_dpo_dataset_local_1800.jsonl` |
| SFT | `02_run_sft.py` | ✅ Done | `models/sft_finqa_llama3_final/` |
| DPO | `03_run_dpo.py` | ✅ Done | `models/dpo_finqa_llama3_aligned_final/` |
| Merge + Eval + Portfolio | `04–06`, `README.md` | 🔄 Phase 4 (this session) | — |

### SFT Training Summary
- **Config:** `configs/sft_config.yaml` — LoRA r=16, α=32, target `[q,k,v,o]_proj`, 3 epochs
- **Dataset:** Full FinQA train split (downloaded from GitHub at runtime), 393 steps
- **Metrics:** Train loss 2.93 → 1.03 | Token accuracy 49.9% → 74.8%
- **Saved adapter:** `models/sft_finqa_llama3_final/` (PEFT v0.18.1)

### DPO Training Summary
- **Config:** `configs/dpo_config.yaml` — β=0.1, 4-bit NF4 quantization, 1 epoch
- **Dataset:** 1,800 synthetic preference triplets (50% math calculation, 50% unanswerable refusal)
- **Generator:** Zephyr-7B-β via `generate_data_RLAIF.py` using multi-GPU spawn parallelism
- **Metrics:** DPO loss 0.18 → 0.055 | Rewards/accuracy 85.6% → 98.1%
- **Saved adapter:** `models/dpo_finqa_llama3_aligned_final/`

### Adapter Architecture Note
The DPO adapter was initialized from the SFT adapter weights and further updated by DPO training.
It is stored as a **single PEFT adapter** on top of `meta-llama/Meta-Llama-3-8B`.
Loading: `PeftModel.from_pretrained(base_model, "models/dpo_finqa_llama3_aligned_final")` gives the full SFT+DPO model.
No adapter stacking required.

### Known Issues / Latent Bugs
- **`src/utils.py` line 92:** `output.replace(...)` is called on a `torch.Tensor` returned by `model.generate()`.
  This would raise `AttributeError` at runtime. The 1,800-sample dataset was generated with a prior version of
  the script. The data is valid; the script has a latent regression. **Not fixed in Phase 4** — the data
  already exists and the script is not used downstream.

### Empty Stubs (pre-Phase 4)
`src/data_formatting.py`, `src/metrics.py`, `README.md`, `.env.example`, `requirements.txt`,
`scripts/04_merge_adapters.py` — all were 1-line empty files.

---

## Phase 4 Implementation Log (2026-04-25)

### Approved Scope (confirmed by user)
Implement evaluation & portfolio packaging:
1. `scripts/04_merge_adapters.py` — merge DPO LoRA locally; push **adapter only** (not merged 16GB model) to HF Hub
2. `scripts/05_llm_judge_eval.py` — 100 FinQA test prompts × 3 models (Base/SFT/DPO), scored by Groq Llama-3.3-70B judge on: Faithfulness (1–5), Reasoning Accuracy (1–5), Hallucination (yes/no)
3. `scripts/06_visualize_results.py` — Matplotlib bar charts + SFT/DPO training loss curves
4. `scripts/run_eval.sh` — launcher script
5. `src/data_formatting.py` — populated with shared formatting helpers extracted from training scripts
6. `src/metrics.py` — judge prompt builder + score parser + summary stats
7. `configs/eval_config.yaml` — evaluation configuration (judge model, test set, HF repo)
8. `README.md` — full professional portfolio README
9. `.env.example`, `requirements.txt` — populated

### Design Decisions Made
- **Judge model:** Groq free tier, `llama-3.3-70b-versatile` (70B, competitive with GPT-4o, free)
- **Test set difficulty:** Intermediate (FinQA test split — multi-step percentage change, table-grounded QA)
- **HF Hub strategy:** Push adapter only (~150MB) not merged model (~16GB). Repo auto-created by script.
- **HF repo:** `G-Maxime-N/llama3-8b-finqa-dpo` — update in `configs/eval_config.yaml` if HF username differs
- **Third metric added:** Hallucination rate (binary, from judge) — directly measures DPO's core contribution
- **Training curves:** Plotted from existing `trainer_state.json` files at zero additional compute cost

### Files Created in Phase 4 — Status: ✅ COMPLETE (2026-04-25)

| File | Status | Notes |
|---|---|---|
| `configs/eval_config.yaml` | ✅ Created | Judge model, test set, HF repo, model paths |
| `src/data_formatting.py` | ✅ Created | `format_finqa_to_prompt`, `apply_llama3_chat_template`, `LLAMA3_CHAT_TEMPLATE` |
| `src/metrics.py` | ✅ Created | `build_judge_prompt`, `parse_judge_response`, `compute_summary_stats` |
| `scripts/04_merge_adapters.py` | ✅ Created | GPU auto-detect (≥16GB VRAM → CUDA, else CPU); adapter push to HF Hub |
| `scripts/05_llm_judge_eval.py` | ✅ Created | Sequential 3-model eval; crash-safe partial CSV; Groq rate-limit sleep |
| `scripts/06_visualize_results.py` | ✅ Created | 3 bar charts + SFT/DPO training curves from trainer_state.json |
| `scripts/run_eval.sh` | ✅ Created | SLURM job (1 GPU, 4h limit); matches run_dpo.sh structure; `post-training` env |
| `.env.example` | ✅ Created | `GROQ_API_KEY`, `HF_TOKEN` |
| `requirements.txt` | ✅ Created | Pinned to peft==0.18.1 era |
| `README.md` | ✅ Created | Portfolio README: objective, Mermaid arch diagram, results table, side-by-side examples, How to Run, references |
| `Project_Notes.md` | ✅ Created | This file |

**Smoke tests:** All `src/` module imports and unit assertions pass.

**Pending (user action required):**
1. Copy `.env.example` → `.env`, add `GROQ_API_KEY` and `HF_TOKEN`
2. Verify `hf_adapter_repo: "G-Maxime-N/llama3-8b-finqa-dpo"` in `configs/eval_config.yaml` matches your HF username
3. Run `python scripts/04_merge_adapters.py` (merge + HF push)
4. Run `sbatch scripts/run_eval.sh` (evaluation + visualization)

---

## Approved Deviations from Original Plan

| # | Original Spec | Deviation | Reason | Approved |
|---|---|---|---|---|
| 1 | Push merged standalone model to HF Hub | Push LoRA adapter only (~150MB) | 16GB upload unnecessary; adapters are standard industry practice; `merge_and_unload()` still runs locally for inference | ✅ User confirmed |
| 2 | GPT-4o as judge | Groq Llama-3.3-70B | GPT-4o requires paid API; Groq free tier provides equivalent judge quality at 0 cost | ✅ User confirmed |

---

## Operational Issues & Fixes

### Issue 1 — No Space Left on Device (Container Disk Full)

**Error:**
```
RuntimeError: Data processing error: File reconstruction error: IO Error: No space left on device (os error 28)
Segmentation fault (core dumped)
```

**Root cause:**
RunPod containers have a separate 20 GB container disk (`/`) distinct from the network volume (`/workspace`). The HuggingFace model cache defaults to `~/.cache/huggingface/` which lives on the container disk. The Llama-3-8B model weights (~16 GB in safetensors format) cannot fit alongside the OS and Python venv on a 20 GB disk.

**Fix — all Python scripts:**
Add at the top of every script before any HF imports:
```python
os.environ.setdefault("HF_HOME", "/workspace/.cache/huggingface")
os.environ.setdefault("TRANSFORMERS_CACHE", "/workspace/.cache/huggingface/hub")
```

**Fix — `scripts/run_eval.sh`:**
```bash
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub
```
The network volume (`/workspace`) has effectively unlimited space on RunPod; all model downloads now land there instead of the container disk.

---

### Issue 2 — GatedRepoError 401 Unauthorized (Missing HF Token)

**Error:**
```
huggingface_hub.errors.GatedRepoError: 401 Client Error.
OSError: You are trying to access a gated repo.
```

**Root cause:**
`meta-llama/Meta-Llama-3-8B` is a gated repository. The HuggingFace Hub library authenticates via the environment variable `HF_TOKEN`, but the project `.env` file stores the token under `HF_API_KEY`. The token was never exported to the shell or passed to the Hub library, so all download requests were rejected.

**Fix 1 — `scripts/run_eval.sh`:**
```bash
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)
```

**Fix 2 — Python scripts:**
```python
hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
if hf_token:
    from huggingface_hub import login as hf_login
    hf_login(token=hf_token, add_to_git_credential=False)
```

---

### Issue 3 — AttributeError / KeyError: 'shape' during Inference

**Error:**
```
KeyError: 'shape'
AttributeError
  File "05_llm_judge_eval.py", line 101, in generate_response
  File "transformers/tokenization_utils_base.py", line 288, in __getattr__
```

**Root cause:**
In newer versions of `transformers` (≥4.43), `tokenizer.apply_chat_template(..., return_tensors="pt")` returns a `BatchEncoding` object instead of a plain `torch.Tensor`. Passing it directly to `model.generate()` causes an `AttributeError` when the model tries to access `.shape`.

**Fix — `scripts/05_llm_judge_eval.py`:**
```python
result = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt")
# Newer transformers returns BatchEncoding; older returns a plain tensor
input_ids = (result.input_ids if hasattr(result, "input_ids") else result).to(model.device)
```

---

### Issue 3b — Same BatchEncoding Bug in `generate_data_RLAIF.py`

**Error:**
```
TypeError: ones_like(): argument 'input' (position 1) must be Tensor, not BatchEncoding
```

**Root cause:** Same as Issue 3 — `apply_chat_template(..., return_tensors="pt")` returns `BatchEncoding` in transformers ≥4.43. Affected `generate_candidate()` in `scripts/generate_data_RLAIF.py`.

**Fix:**
```python
result = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt")
input_ids = (result.input_ids if hasattr(result, "input_ids") else result).to(model.device)
```

---

### Issue 4 — Missing Attention Mask Warning

**Warning:**
```
[transformers] The attention mask is not set and cannot be inferred from input because
pad token is same as eos token. As a consequence, you may observe unexpected behavior.
```

**Root cause:**
Llama-3 uses the same token for both padding and EOS. When `attention_mask` is not passed to `model.generate()`, transformers cannot infer it and falls back to attending over all tokens including padding.

**Fix — all inference scripts:**
```python
attention_mask = torch.ones_like(input_ids)
output_ids = model.generate(input_ids, attention_mask=attention_mask, ...)
```

---

### Issue 5 — Model Running on CPU Instead of GPU (PyTorch CUDA Version Mismatch)

**Symptom:**
Inference extremely slow — 1/100 samples not completing after many minutes. `nvidia-smi` showed 0% GPU utilization. bitsandbytes was using `backends/cpu/ops.py`.

**Root cause:**
The PyTorch installed in the venv (`torch.version.cuda = 13.0`) was compiled for a CUDA version newer than the system driver supports (CUDA 12.4 / driver 550.127.05). `torch.cuda.is_available()` returned `False`, so `device_map="auto"` silently fell back to CPU.

**Diagnosis:**
```bash
nvidia-smi   # check driver / CUDA version
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

**Fix — reinstall PyTorch matching the system CUDA driver:**
```bash
uv pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124 \
    --force-reinstall
uv pip install "typing_extensions>=4.13.0" --upgrade
```
After reinstall: `CUDA available: True`, `GPU: NVIDIA GeForce RTX 4090`.

**Note for future RunPod pods:** always verify `torch.cuda.is_available()` before launching long jobs. Match the `cuXXX` wheel to the CUDA version shown in `nvidia-smi`.

---

## References
- Zheng et al. (2023) — "Judging LLM-as-a-Judge" (MT-Bench paper)
- Rafailov et al. (2023) — "Direct Preference Optimization"
- PEFT `merge_and_unload` docs — https://huggingface.co/docs/peft
- FinQA dataset — https://github.com/czyssrs/FinQA
