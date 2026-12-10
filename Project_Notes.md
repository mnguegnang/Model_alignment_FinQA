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
- ~~**`src/utils.py` line 92:** `output.replace(...)` called on a `torch.Tensor`~~ — **stale**: the current
  code decodes to `str` before `.replace()`; no bug exists. (`src/utils.py` is legacy — the RLAIF pipeline
  in `scripts/generate_data_RLAIF.py` replaced it.)
- See **Phase 5 (2026-07-12)** below for the stop-token bug that invalidated the original evaluation
  and DPO dataset, and its fix.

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

## Phase 5 Implementation Log (2026-07-12) — Evaluation Overhaul & Root-Cause Fixes

### Root cause found: missing <|eot_id|> stop token
The custom chat template terminates assistant turns with `<|eot_id|>` (128009), but the
Llama-3 *base* tokenizer's `eos_token` is `<|end_of_text|>` (128001). No inference call
passed `<|eot_id|>` to `model.generate()`, so generation ran past the end of every answer
and hallucinated additional "assistant" turns until `max_new_tokens`. Consequences:
1. **Evaluation artifact:** the judge scored the degenerate blobs → the reported "87–96%
   hallucination" was noise. After truncating to the first `</answer>`, the SAME
   checkpoints score **47% exact match [38, 57]** vs FinQA `exe_ans` with **1% ungrounded
   citations** (see `results/exact_match_summary.csv`).
2. **Poisoned DPO data:** 1,645/1,647 "chosen" responses in
   `data/finqa_dpo_dataset_rlaif.jsonl` carry runaway tails, and the dataset contains
   **0 refusal pairs** (the README's "50% refusal" described the older synthetic set).
   DPO was trained to prefer degenerate outputs — hence no gain over SFT.

### Changes (all verified: 46-check unit suite + real-data runs pass)
| Area | File(s) | Change |
|---|---|---|
| Stop tokens + truncation | `src/generation.py` (new), all `generate()` call sites | `eos_token_id=get_stop_token_ids(tok)` (eos + `<|eot_id|>`); `truncate_response()` cuts at first `</answer>` / refusal / runaway marker |
| Deterministic eval | `scripts/07_exact_match_eval.py` (new), `src/metrics.py` | Exact match vs `exe_ans` (official FinQA metric), number-grounding hallucination check on `<thought>` citations, 95% bootstrap CIs |
| Judge eval | `scripts/05_llm_judge_eval.py` | Greedy decoding; seeded random test sample; +50-prompt unanswerable split (`make_unanswerable`: gold evidence deleted); gold references from `gold_inds`+`program`; hallucination from *faithfulness* ≤ 2 (not reasoning); strict Prometheus parser (no digit-anywhere fallback) |
| RLAIF data | `scripts/generate_data_RLAIF.py` | Stop-fix + truncation on candidates; position-swapped Zephyr annotation (order-consistent verdicts only, Zheng et al. 2023 §3.2); 30% refusal pairs (chosen = verbatim refusal, rejected = model's own fabrication) |
| DPO reference model | `scripts/03_run_dpo.py`, `configs/dpo_config.yaml` | SFT adapter merged into base first (`--merge-only` for torchrun); fresh LoRA via `peft_config`; `ref_model=None` now = merged SFT policy (Rafailov et al. 2023 §4). β 0.3→0.1 (paper default). Completions end with `<|eot_id|>`, not `<|end_of_text|>` |
| SFT | `scripts/02_run_sft.py`, `configs/sft_config.yaml` | Prompt-completion format + `completion_only_loss=True` (trl ≥ 0.17); validation re-enabled (`eval_strategy: epoch`, `prediction_loss_only=True` avoids the logits OOM) |
| Eval config | `configs/eval_config.yaml` | `temperature: 0.0`; `refusal_set_size: 50`; `sample_seed: 42`; DPO model now loads on the SFT-merged base (loading on raw base silently drops SFT weights) |
| Visualisation | `scripts/06_visualize_results.py` | Exact-match/grounding/refusal chart with CIs; Prometheus title (was stale "Groq Llama-3.3-70B"); graceful skip when trainer states absent |
| Docs | `README.md` | Postmortem section; deterministic results table; fixed β/epoch inconsistencies; FinQA citation Zheng→Chen et al. 2021; adapter-loading instructions for the SFT-merged base |

### Verified locally (CPU-only machine, 2026-07-12)
- `python -m py_compile` on all 10 scripts/modules — OK
- 46-check unit suite (real SFT tokenizer vocab, real eval responses, 200 real FinQA test
  samples for `make_unanswerable`, parsers, bootstrap) — ALL PASS
- `07_exact_match_eval.py` on `results/eval_responses.csv` — runs end-to-end (table above)
- `05` module import + `load_test_samples` (live FinQA URL, 10+5 split) — OK
- `06_visualize_results.py` — regenerates `eval_scores_chart.png` + `exact_match_chart.png`
- NOT runnable locally (no GPU, no trl): full 02/03/05-inference/RLAIF passes — compile-checked;
  re-run on RunPod: `generate_data_RLAIF.py` → `run_dpo.sh` → `run_eval.sh`

### Pending (requires GPU pod)
1. Regenerate preference data: `python scripts/generate_data_RLAIF.py`
2. Re-run DPO: `python scripts/03_run_dpo.py` (auto-merges SFT first)
3. Re-evaluate: `bash scripts/run_eval.sh` (now includes the refusal split + exact match)

---

## Phase 6 Implementation Log (2026-07-12) — Full DSPy Integration

### What was built (https://dspy.ai — Khattab et al. 2023; MIPROv2: Opsahl-Ong et al. 2024)
| Component | File | Notes |
|---|---|---|
| Task signature + program | `src/dspy_program.py` | `FinancialQA` (context, question → reasoning, answer) in `ChainOfThought`; refusal contract in the signature docstring |
| Judge module | `src/dspy_program.py` | `FaithfulnessJudge` / `DSPyJudge` — optional LLM-judge alternative to Prometheus/Groq |
| Metric | `finqa_metric` | Reuses the deterministic scorers from Phase 5 (exact match vs `exe_ans`, verbatim refusal, number-grounding on `reasoning`); trace-mode accepts only perfect traces for demo bootstrapping |
| Datasets | `build_dspy_datasets` | Seeded `dspy.Example`s from FinQA train (optimiser) + test (dev); 30% unanswerable via `make_unanswerable` |
| LM config | `configure_lm` | LiteLLM strings — local vLLM (`openai/... @ api_base`) or Groq; `num_retries=8` (Groq free tier TPM-throttles ~2K-token FinQA contexts) |
| Optimiser CLI | `scripts/08_dspy_optimize.py` | `dspy.Evaluate` baseline → `BootstrapFewShot` / `BootstrapFewShotWithRandomSearch` / `MIPROv2 (auto=light\|medium\|heavy, separate --prompt-lm)` → re-eval → save |
| Artifacts | `models/dspy/finqa_program.json`, `configs/dspy_optimized_prompt.md`, `models/dspy/optimization_summary.json` | Prompt export lets the non-DSPy pipeline (SFT data, judge prompts) adopt optimised instructions/demos |
| Refactor | `src/data_formatting.py` | `format_finqa_context()` extracted so DSPy gets separate context/question fields |

### Verified (2026-07-12, isolated venv with dspy 3.2.1 — local env untouched)
- 19-check suite (`DummyLM`): dataset construction from real FinQA data, program forward,
  all 7 metric branches, `dspy.Evaluate` per-example scores, `BootstrapFewShot` compile
  (demos bootstrapped), save/load roundtrip, prompt export, judge typed outputs — ALL PASS
- Real-LM smoke test: `08_dspy_optimize.py --task-lm groq/llama-3.1-8b-instant --eval-only`
  ran the full CLI path against live Groq; free-tier TPM throttling observed → `num_retries=8`
  added to `configure_lm`
- Real optimisation runs (Option A: vLLM-served local model + `--optimizer mipro`) require the
  RunPod pod — run after the Phase 5 retraining so the optimised prompt targets the final model

## Phase 7 Implementation Log (2026-07-12) — Judge Calibration (DSPy judge completed)

### Motivation
Prometheus 2's verdicts have never been validated against a human on this task — and its
pre-fix output (faithfulness ≈1.2/5 for all models) shows why validation matters. Per Huyen
(*AI Engineering* ch. 4) and Zheng et al. 2023 (MT-Bench §4), a judge earns trust only via
measured human agreement. `DSPyJudge` (Phase 6 scaffold) is now fully wired in.

### What was built
| Component | File | Notes |
|---|---|---|
| Human labeling CLI | `scripts/09_label_judge_samples.py` | Blind (model identity hidden), stratified over (model, question_type), crash-safe append + resume, same rubric text as the judges. Fixed in this phase: sample no longer overshoots `--n` when strata > n; Ctrl-D/EOF exits gracefully with progress saved |
| Agreement metrics | `src/metrics.py` | `cohen_kappa` (Cohen 1960), `weighted_kappa` (quadratic, Cohen 1968), `kappa_bootstrap_ci` — all validated against scikit-learn as an independent oracle (40 random trials, exact match to 1e-9) |
| Judge examples + metric | `src/dspy_program.py` | `build_judge_examples`, `judge_metric` (1.0 = hallucination verdict matches human AND faithfulness within ±1; hallucination mismatch = 0), `split_user_prompt` (exact roundtrip verified on 50 real FinQA prompts) |
| Calibration CLI | `scripts/10_judge_calibration.py` | Joins human labels ⋈ responses ⋈ Prometheus scores; reports κ table for Prometheus / DSPy-baseline / DSPy-optimized (BootstrapFewShot on a disjoint stratified train slice, scored on held-out); saves `models/dspy/judge_program.json`, `configs/dspy_judge_prompt.md`, `results/judge_calibration.json` |

### Verified (2026-07-12)
- 19-check labeling-tool suite (simulated stdin: validation, blinding, resume, skip, EOF, n-cap, stratification)
- 11-check kappa suite vs sklearn oracle + 17-check judge-pipeline suite (DummyLM: metric branches, split, optimization loop, save/load)
- Real CLI run of `--skip-dspy` against actual `eval_scores.csv` (synthetic stand-in labels): κ computed correctly
- Live Groq run of the full three-way path (small n)
- **Real conclusions still require the user's ~40 human labels** (`09_label_judge_samples.py --n 40`);
  synthetic labels were used only to test the machinery and live in the scratchpad, not `results/`

### Decision rule
Report judge-based scores only when hallucination κ ≥ ~0.4 (moderate, Landis & Koch 1977);
otherwise rely on the deterministic metrics (07). At n≈40 labels, CIs stay wide — directional only.

---

## Phase 8 Implementation Log (2026-07-28) — Metric & Validation Overhaul

### Root problem found
`08_dspy_optimize.py` passed `valset=devset` to MIPROv2 and then reported the optimised
score **on that same devset**. Since MIPROv2 selects its best candidate by the valset, the
reported gain was optimistically biased — selection bias per Cawley & Talbot (2010, *JMLR*
11:2079–2107 §3–4); ESL 2nd ed. §7.10.2 "the wrong way to do cross-validation"; Varma &
Simon (2006, *BMC Bioinformatics* 7:91) show nested CV restores a near-unbiased estimate.
Secondary hygiene issue: the dev set was drawn from the FinQA **test** split, which scripts
05/07 also report on.

### Metric evidence (measured on results/eval_responses.csv, n=100/model)
| | SFT | SFT+DPO |
|---|---|---|
| Execution accuracy | 47.0% | 47.0% |
| Program accuracy | 56.0% | 56.0% |
| Right answer, wrong program | 5–6% | 5–6% |
| Wrong answer, right program | 12–13% | 12–13% |

The old metric scored only execution accuracy → blind to ~18% of samples.

### What changed
| Component | File | Notes |
|---|---|---|
| FinQA program accuracy | `src/metrics.py` | `extract_program`, `parse_program`, `programs_match` — Chen et al. 2021 (arXiv:2109.00122 §5) second official metric. Normalises `const_` prefixes, `$`/comma formatting, and commutative operand order (add/multiply). Arity-aware arg splitting so `subtract($5,829, 5735)` isn't mis-split while `subtract(1000, 234)` stays binary |
| Graded composite metric | `src/dspy_program.py` | 1.0 answer+program / 0.7 answer only / 0.5 program only / 0.3 false refusal / **0.2 cap on any fabricated figure** / 0.0 both wrong; unanswerable: 1.0 refusal, 0.0 fabrication. Hallucination deliberately scores below an honest refusal (domain asymmetry, user-approved) |
| CV pool + stratified folds | `src/dspy_program.py` | `build_optimization_pool` (FinQA **train** split only), `stratified_folds` balanced on question_type with a cross-stratum cursor so remainders spread evenly (sklearn StratifiedKFold behaviour) |
| Nested k-fold CV | `scripts/08_dspy_optimize.py` | Rewritten: `--mode cv` (default, k=5) scores each fold on data the optimiser never saw; final refit on the full pool produces the shipped program (ESL §7.10). Paired percentile bootstrap over pooled per-example differences instead of a k-fold paired t-test (Dietterich 1998, *Neural Computation* 10(7) — inflated Type I error). Also `--mode single` and `--mode eval-only` |
| Program accuracy in reporting | `scripts/07_exact_match_eval.py` | New `program_accuracy` and `answer_and_program` columns; gold programs joined from the FinQA test split by `sample_id`, degrading gracefully if unavailable |

### Verified budget (read from dspy 3.2.1 source, not assumed)
`AUTO_RUN_SETTINGS["medium"] = {"n": 12, "val_size": 300}`;
`num_trials = max(2·num_vars·log2(n), 1.5·n)` = **18** for this single-predictor program;
`minibatch_size=35`, full eval every 5 trials → ≈2.4k task-LM calls per run, so k=5 plus the
final refit ≈ **15k calls** (~2–6h on one RTX 4090 via vLLM). Also confirmed
`requires_permission_to_run` is deprecated in 3.2.1 and no longer prompts, so batch runs
on RunPod will not hang.

### Bugs found and fixed by the tests during this phase
1. Program-argument splitter broke numbers with thousands separators (`$5,829` → `$5` + `829`) — fixed with arity-aware splitting + regression test.
2. `stratified_folds` gave sizes 13/13/12/11/11 for n=60,k=5 because every stratum restarted dealing at fold 0 — fixed with a continuous cross-stratum cursor.

### Silent-failure guards (added after a live run proved the need)
A Groq smoke run failed on an **expired API key** and the script still printed a tidy
`baseline 0.0% / optimized 0.0% / "no reliable improvement"` table — a total infrastructure
failure was indistinguishable from a negative result. The same trap applies to an
unreachable vLLM port. Two guards added to `08_dspy_optimize.py`:
1. `preflight_lm_check` — one cheap LM call before any long run; on failure prints the
   concrete cause (dead endpoint vs expired key vs model-name mismatch) and exits 2.
   Verified live against both real failure modes.
2. Failure-rate guard in `evaluate_program` — `failure_score=-1.0` sentinel distinguishes
   an errored call from a legitimate 0; if >10% of examples error the run raises rather
   than reporting a score built from errors.

**Operational note:** `configure_lm` sets `num_retries=8`, so when the LM is broken each
call retries with exponential backoff — failure without pre-flight is very slow. Always
let the pre-flight probe run (do not pass `--skip-preflight`).

### Verified (2026-07-28)
- 5-check guard suite (pre-flight exit code, failure-guard RuntimeError, no false positives on a healthy LM)
- 49-check CV/metric suite: program matching (incl. real FinQA gold programs), all 8 graded score levels, pool hygiene (zero test-split leakage), fold partition/balance/determinism, nested CV loop end-to-end under DummyLM
- 30-check regression: generation fixes, deterministic scorers, formatting/unanswerable augmentation, kappa vs sklearn, judge path, calibration helpers, labeling CLI
- Real run of `07_exact_match_eval.py` with gold programs attached for 300/300 rows
- Live Groq run of the nested-CV path

## Rehearsal Run Log (2026-12-09) — transformers 5.22.2 / TRL 1.19.0

### Fixes
- `02_run_sft.py`, `03_run_dpo.py`: removed `logging_dir` (dropped from `TrainingArguments` in transformers v5; unused, logging goes to MLflow).
- `02_run_sft.py`: `warmup_ratio` → `warmup_steps=float(cfg["warmup_ratio"])` (v5: a float in [0, 1) is a ratio). Both configs verified to build; 75 CPU tests pass.
- `gate_check.py`: the SFT gate failed on `eot_rate` 0.97 < 0.99 because the `</answer>` stop string halts refusals before `<|eot_id|>` (6/200 dev refusals; regenerated without the stop string, all 6 emit `<|eot_id|>` next). The 0.99 threshold now applies to `clean_stop_rate` (`eot` or `stop_string`); `eot_rate` is still reported. Re-run on the same scores: PASS (clean_stop 1.00, runaway 0.00, false_refusal 0.03 = limit).

### Results
- Stage 0b (`00_check_special_tokens.py`): input-embedding norms of tokens 128006/128007/128009 ≈ 1e-21, output ≈ 0.44 → `needs_fix=true`, so SFT applies mean-init (choice 5 below).

### Open
- `00_check_special_tokens.py` records `commit: null`: transformers v5 no longer sets `config._commit_hash`. The loaded revision is correct (pinned in `state/revisions.json`); record the resolved revision instead.

### Full run result (2026-12-10)
- All 19 stages done. Test: SFT 74.8% EM, DPO +0.1 pt [−0.3, +0.6] (no effect). Interpretation, defects and next steps (H1–H9): `RESULTS_REPORT.md`; plan status: `IMPROVEMENT_PLAN.md` §8. Figures: `scripts/12_report_figures.py` → `results/figures/`.

- No-retraining hallucination work (H1–H3, H5, H8) implemented: refusal = answer is the sentence; `outcome` column; confidence-target scores; `<model>+abstain` variant; coverage-floor τ (`11 --min-coverage`); SC samples in `<model>.sc.jsonl` sidecars; `13_tune_consistency_check.py` (H5 not adopted on dev); `05 --gold-evidence`. Commands: `TESTING_GUIDE.md` Part C. Final backup: `/workspace/backups/final_2026-12-10_0638.tar`.

- 2026-12-10 H1 adopted on test (τ = 0.5 from dev): risk 23.7% → 19.4%, coverage 93.8%, fabrication 11.7% → 8.3%. README rewritten (one figure: `results/test/headline.png`, no links to ignored docs).

### Environment notes
- Standalone scripts do not read `.env`: set `PIPELINE_STATE_DIR`, `MLFLOW_TRACKING_URI`, `HF_HOME` and `export HF_TOKEN="$(.venv/bin/python -m src.hf_auth)"` in each new shell (`.env` must be chmod 600). `run_pipeline.sh` does the token step itself.
- `/workspace` is a GeeseFS (S3) mount without chmod support: huggingface_hub's "Could not set the permissions … .incomplete" warnings are harmless (blob hashes verified).

## References
- Zheng et al. (2023) — "Judging LLM-as-a-Judge" (MT-Bench paper)
- Rafailov et al. (2023) — "Direct Preference Optimization"
- Kim et al. (2024) — "Prometheus 2"
- Chen et al. (2021) — "FinQA: A Dataset of Numerical Reasoning over Financial Data"
- Huyen (2025) — *AI Engineering*, ch. 3–4 (exact evaluation > judges when ground truth exists; evaluate your evaluator)
- PEFT `merge_and_unload` docs — https://huggingface.co/docs/peft
- FinQA dataset — https://github.com/czyssrs/FinQA

## Conflicts Pending Reconciliation

## [2026-12-08] Network volume size
- **Approved deviation:** Issue 1 states the RunPod network volume has "effectively unlimited space".
- **Review finding:** network volumes have a fixed size that can grow but never shrink (docs.runpod.io/storage/network-volumes, "Create a network volume"); see docs/RUNPOD_GUIDE.md §3.
- **Conflict:** sizing decisions based on Issue 1 would under-provision.
- **Status:** unresolved, requires user decision

## [2026-12-08] Implementation choices made while applying IMPROVEMENT_PLAN.md
- **Approved deviation:** DPO trained in 4-bit on a 24 GB RTX 4090; preferences labelled by Zephyr-7B.
- **Review finding:** P2-5 asks for one precision end to end; P2-3 asks for rule labels.
- **Conflict / choices taken (each reversible in configs):**
  1. DPO, merges and evaluation now run in bf16 (`precision: "bf16"`); a 24 GB GPU needs `precision: "4bit"`.
  2. Zephyr is no longer called; prompts the rules cannot order give no pair.
  3. P1-4 with the HF backend checks the grammar after decoding (violation = abstention); only the vLLM backend constrains during decoding.
  4. DPO checkpoint selection uses held-out reward accuracy, not dev selective risk (selection by dev risk is possible with `05 --split dev` across checkpoints).
  5. P2-4: if the norms are zero, the mean-init + trainable-tokens option is applied automatically; switching to Llama-3-8B-Instruct was not chosen.
  6. FinQA train and test share 243 of 278 test company-years (different pages of the same annual report); they share 0 pages. The disjointness assertion is at page level.
- **Status:** unresolved, requires user decision
