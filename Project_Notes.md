# Project Notes — Financial Model Alignment (FMAP)

**Blueprint Reference:** Internal PI spec — LLM post-training pipeline for financial QA alignment  
**Base Model:** `meta-llama/Meta-Llama-3-8B`  
**Dataset:** FinQA (Zheng et al., 2021) + synthetic RLAIF preference data via Zephyr-7B-β  
**Maintained by:** Gabin-Maxime  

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
- **HF repo:** `Gabin-Maxime/llama3-8b-finqa-dpo` — update in `configs/eval_config.yaml` if HF username differs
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
2. Verify `hf_adapter_repo: "Gabin-Maxime/llama3-8b-finqa-dpo"` in `configs/eval_config.yaml` matches your HF username
3. Run `python scripts/04_merge_adapters.py` (merge + HF push)
4. Run `sbatch scripts/run_eval.sh` (evaluation + visualization)

---

## Approved Deviations from Original Plan

| # | Original Spec | Deviation | Reason | Approved |
|---|---|---|---|---|
| 1 | Push merged standalone model to HF Hub | Push LoRA adapter only (~150MB) | 16GB upload unnecessary; adapters are standard industry practice; `merge_and_unload()` still runs locally for inference | ✅ User confirmed |
| 2 | GPT-4o as judge | Groq Llama-3.3-70B | GPT-4o requires paid API; Groq free tier provides equivalent judge quality at 0 cost | ✅ User confirmed |

---

## References
- Zheng et al. (2023) — "Judging LLM-as-a-Judge" (MT-Bench paper)
- Rafailov et al. (2023) — "Direct Preference Optimization"
- PEFT `merge_and_unload` docs — https://huggingface.co/docs/peft
- FinQA dataset — https://github.com/czyssrs/FinQA
