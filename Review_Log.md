# Review log

Reviewer-owned. Entry format: `~/.claude/prompts/ml-project-docs.prompt.md`.
Baseline for every regression line: commit fd3c959 with **no test suite** (pytest collected 0).
Post-fix suite in the uv `.venv`: 75 passed, 0 skipped.

## [2026-12-08 11:00] Gold-program join breaks on the next evaluation run (P0-1)
- **Severity / Confidence:** Critical / Confirmed
- **Evidence:** old `scripts/07_exact_match_eval.py` `attach_gold_programs` maps `sample_id` to the positional split index. Old `05` stored `sample_id` as the position in a seeded, shuffled sample. Reproduction: the legacy function on 100 test items shuffled with `random.Random(42)` printed "Gold programs attached for 100/100 rows", and **100 of 100 were the wrong program**.
- **Impact:** program accuracy silently wrong on every row after any re-run.
- **Fix applied:** frozen item sets carry `uid`, FinQA `id`, `split_index`, gold program and gold evidence (`scripts/00_prepare_data.py`, `src/runtime.make_item`). Scoring joins on `uid` and raises `JoinError` on a missing item or missing gold (`src/evaluation.score_rows`).
- **Regression guard:** no suite → 58 pass / 0 fail. Tests: `test_join_on_uid_with_shuffled_order`, `test_join_fails_loudly`.
- **Files modified:** src/evaluation.py, src/runtime.py, scripts/00_prepare_data.py, scripts/07_exact_match_eval.py

## [2026-12-08 11:00] Evaluation too small, and the refusal split empties at full size (P0-2)
- **Severity / Confidence:** High / Confirmed
- **Evidence:** `test_set_size: 100`. Old `load_test_samples` drew unanswerables from `pool[n:]`, which is empty at n = 1,147. Now `data/processed/test_items.jsonl` holds 1,147 answerable + 300 unanswerable items (100 per type); dev holds 883 + 150.
- **Impact:** CIs of about ±10 points, and refusal never measured at full size.
- **Fix applied:** full split; a separate seeded unanswerable sample with an exact-count assertion (`build_unanswerable_set`); paired bootstrap and exact McNemar (`src/stats.py`, `paired_comparisons`).
- **Regression guard:** 58 pass. Tests: `test_unanswerable_set_exact_and_balanced`, `test_mcnemar_exact_values`, `test_summary_reports_named_rates_and_paired`.
- **Files modified:** configs/eval_config.yaml, src/data_formatting.py, src/stats.py, src/evaluation.py

## [2026-12-08 11:00] The "1% hallucination" figure covers 1 failure mode (P0-3)
- **Severity / Confidence:** High / Likely (the plan's measurement; re-score below confirms part of it)
- **Evidence:** `grounding_report` checks only numbers cited in `<thought>`.
- **Fix applied:** per-model rates, each with a bootstrap CI: `exact_match`, `coverage`, `selective_risk` (headline, reported with coverage), `wrong_answer_rate`, `false_refusal_rate`, `ungrounded_number_rate`, `fabrication_on_unanswerable`, refusal recall per type, evidence precision and recall, program accuracy, tag-versus-executor disagreement, runaway rate, eot rate, grammar-violation rate.
- **Regression guard:** 58 pass. Test: `test_summary_reports_named_rates_and_paired`.
- **Files modified:** src/metrics.py, src/evaluation.py, scripts/07_exact_match_eval.py

## [2026-12-08 11:00] Unanswerable split leaks and has only 1 easy type (P0-4)
- **Severity / Confidence:** High / Confirmed
- **Evidence:** deletion items now pass the plan's Appendix A test: leak = 0 for `evidence_deleted` and `cross_document` on test and dev (script output). A second leak turned up while building `period_swap`: some questions quote their own operands ("$ 367 million after-tax gain ( $ 581 million pretax )") and stay answerable whatever the year. They are now excluded (0 of 100 remain).
- **Fix applied:** leak filter in `make_unanswerable`; new `make_period_swap` and `make_cross_document`; `unanswerable_type` tags; per-type refusal recall.
- **Regression guard:** 58 pass. Tests: `test_deletion_leak_is_zero_on_test`, `test_period_swap_year_absent_from_context`, `test_cross_document_needs_other_filing`.
- **Files modified:** src/data_formatting.py, src/finqa_data.py

## [2026-12-08 11:00] Prometheus prompt format and right-truncation (P0-5)
- **Severity / Confidence:** High / Likely (no judge run is possible on CPU)
- **Fix applied:** `scripts/05b_judge_eval.py` wraps each prompt with the judge's chat template plus the model card's system message, counts tokens with the judge tokenizer, never truncates (`judge_skipped`), reports parse errors, and keeps the 09/10 calibration contract. Judge numbers stay non-evidence until kappa ≥ 0.4 (MLflow tag `judge_validated=pending_09_10`).
- **Regression guard:** compile only. Behaviour UNVERIFIED.
- **Files modified:** scripts/05b_judge_eval.py (legacy 05 moved to scripts/legacy/)

## [2026-12-08 11:00] Reproducibility guards (P0-6)
- **Severity / Confidence:** High / Confirmed
- **Evidence:** baseline: unpinned dependencies; FinQA read from the moving `main` branch; chat template duplicated in 3 scripts; no tests; `run_pipeline.sh` skipped 07 and ran `git push`.
- **Fix applied:** `pyproject.toml` + `uv.lock`, resolved by `uv lock` to torch 2.14.0, transformers 5.22.2, trl 1.19.0, peft 0.22.0, mlflow 3.18.0, dspy 3.5.0 and vllm 0.34.0 (extra). FinQA pinned to commit 0f16e28 with a SHA-256 per split. One prompt and template module. A `tests/` suite. The pipeline runs the tests first, includes 07, and never commits or pushes.
- **Regression guard:** 58 pass. Gates: black clean; ruff 5 → 2 (pre-existing, 10_judge_calibration.py); mypy src 4 → 2 (pre-existing, `metrics.kappa_bootstrap_ci`); bandit Medium 20 → 1.
- **Files modified:** pyproject.toml, uv.lock, requirements.txt, src/finqa_data.py, scripts/run_pipeline.sh, tests/*

## [2026-12-08 11:00] Final answer comes from the model's mental arithmetic (P1-1)
- **Severity / Confidence:** High / Confirmed
- **Evidence:** `src/finqa_executor.py` reproduces exe_ans on **8,281 of 8,281** gold programs (train, dev and test). The 2 first mismatches (DISH/2014/page_64.pdf-1 and -2) came from duplicate row names: FinQA's labels use the last matching row, and the executor now does the same. Re-scoring the committed April responses: SFT 47 → **61** of 100, SFT+DPO 47 → **62** of 100. The plan predicted 59 and 60 without table operations; 2 table-operation items per model make up the difference.
- **Fix applied:** the executed result is the answer; a non-executable program counts as an abstention; the `<answer>` tag stays as a diagnostic.
- **Regression guard:** 58 pass. Tests: `test_executor_reproduces_every_gold_program`, `test_executed_answer_overrides_wrong_tag`.
- **Files modified:** src/finqa_executor.py, src/metrics.py

## [2026-12-08 11:00] Repetition penalty over the prompt and stop-token gaps (P1-2, P1-3)
- **Severity / Confidence:** Medium / Likely
- **Fix applied:** a single `generation_kwargs` with no repetition penalty, eos [128001, 128009] and `stop_strings=["</answer>"]`. Merged directories get `eos_token_id=[128001, 128009]`, `do_sample=False` and the chat template. DSPy local endpoints pass `stop` and `stop_token_ids`. I also fixed a truncation bug in v2 refusals, which were cut before `</answer>`.
- **Regression guard:** 58 pass. `test_truncate_v1_v2_refusal_runaway` was observed failing before the fix and passing after. Also `test_no_repetition_penalty_and_stop_strings`, `test_fix_generation_config`.
- **Files modified:** src/generation.py, src/model_utils.py, src/dspy_program.py

## [2026-12-08 11:00] Ungrounded operands allowed and no abstention by agreement (P1-4, P1-5)
- **Severity / Confidence:** Medium / Likely
- **Fix applied:** a per-example response grammar: evidence ids must be visible in the prompt and operands must come from the context. It accepts 8,280 of 8,281 gold targets; the 1 miss uses a number absent from its own context. The vLLM backend enforces the grammar during decoding; the HF backend checks it afterwards and abstains on a violation. Self-consistency draws k samples and votes by executed value. τ is chosen on dev only, behind an AUROC CI gate.
- **Regression guard:** 58 pass. Grammar, vote, risk-coverage and τ tests.
- **Files modified:** src/constrained.py, src/inference.py, src/evaluation.py, scripts/05_generate_responses.py, scripts/11_tune_abstention.py

## [2026-12-08 11:00] Training data and architecture (P2-1 to P2-5, P3-1, P3-2)
- **Severity / Confidence:** High / Likely (the effects need GPU runs to confirm)
- **Fix applied:**
  - P2-1: v2 indexed prompt with an evidence-plus-program target.
  - P2-2: 15% refusals in SFT with the formatted refusal; reports asserted disjoint from test (0 shared filenames).
  - P2-3: rule-labelled pairs with `pair_type`, a 10% held-out eval split stratified by type, and the best checkpoint chosen by held-out reward accuracy.
  - P2-4: special-token norm check, mean initialisation and PEFT trainable tokens (dict form, because Llama-3's lm_head is untied).
  - P2-5: bf16 end to end, plus a 4th eval row for the merged model.
  - P3-1: optional two-step evidence selection.
  - P3-2: DSPy gets a typed `program` field that the metric executes, and its dev examples now come from the DEV split. They were drawn from test before, which tuned the prompt on the split the reported numbers come from.
- **Regression guard:** unit tests for pairing, holdout and formatting. The trainer paths are covered by `tests/test_smoke_tiny_model.py`, which runs only in the uv `.venv`, so they are UNVERIFIED here.
- **Files modified:** scripts/01_build_preference_pairs.py, 02_run_sft.py, 03_run_dpo.py, 04_merge_adapters.py, 00_check_special_tokens.py, src/preferences.py, src/model_utils.py, src/dspy_program.py, configs/*.yaml

## [2026-12-08 11:00] Interruption safety and MLflow tracking
- **Severity / Confidence:** High / Confirmed (old SFT saved once per epoch; DPO had no `save_steps`)
- **Fix applied:** step checkpoints, resumed through `last_checkpoint` (complete checkpoints only); 1 fsync'ed JSONL line per item for sampling, evaluation and the judge; atomic tmp-then-rename for merges and files; stage markers. Each stage gets 1 MLflow run in SQLite, re-opened from its stored run id. The file store is refused by MLflow ≥ 3.13.
- **Regression guard:** 58 pass. Tests: `test_jsonl_store_resume_and_torn_line`, `test_last_checkpoint_skips_incomplete`, `test_tracking_resumes_same_run` (skipped here because mlflow is absent).
- **Files modified:** src/resume.py, src/tracking.py, all stage scripts, scripts/run_pipeline.sh

## [2026-12-08 11:20] Quality-gate hook blocked: 1 bandit Medium and 2 hidden unpinned downloads
- **Severity / Confidence:** Medium / Confirmed (re-run by the quality-gates hook, then by me)
- **Evidence:** bandit B615 at `src/generation.py:76`: `GenerationConfig.from_pretrained(model_dir)` would resolve a Hub id unpinned. Probe: bandit still flags `local_files_only=True`. 2 more were hidden: a `nosec B615` in `scripts/05b_judge_eval.py:115` covered an unpinned judge tokenizer, and the judge model loaded with no revision. An unpinned judge can change between runs, so it is not a fixed measurement instrument.
- **Fix applied:** `fix_generation_config` refuses non-directories and reads `generation_config.json` with `GenerationConfig.from_dict` (present in transformers 4.48.3 and 5.17.0; 5.22.2 is covered by the `.venv` test run). `load_causal_lm` passes `revision=` explicitly, so the 2 `nosec` comments are gone from `src/model_utils.py`. `05b_judge_eval.py` now requires `prometheus_revision` in `configs/eval_config.yaml`, loads the judge and its tokenizer at that revision, and logs it to MLflow.
- **Regression guard:** fixed 1 | broke 0 | pre-existing 0. Collected 60 → 61 (new `test_fix_generation_config_refuses_hub_id`). A first test edit failed (`KeyError: 'do_sample'`, because `save_pretrained` drops default-valued fields); the test was corrected. bandit Medium/High in src, scripts and tests: 1 → 0.
- **Files modified:** src/generation.py, src/model_utils.py, scripts/05b_judge_eval.py, configs/eval_config.yaml, tests/test_generation.py
- **Note:** the hook asked for this entry in `Developer_Log.md`. That file belongs to the Coder agent, so it is logged here.

## [2026-12-08 11:45] Hub models pinned automatically to a commit SHA
- **Severity / Confidence:** Medium / Confirmed
- **Evidence:** `model_revision: null` in `configs/sft_config.yaml` and `configs/dpo_config.yaml`, and no judge revision. A Hub update between SFT and the DPO merge would mix 2 base-model versions; an unpinned judge is not a fixed instrument. The user asked for the SHA to be filled by code rather than by hand.
- **Fix applied:** `src/model_utils.resolve_revision`: explicit config revision, else the SHA already in `state/revisions.json`, else the current Hub SHA (`HfApi().model_info(id).sha`), written there once and reused by every later stage and restart. Logged as an MLflow tag. All Hub loads go through it (`load_tokenizer`, `load_causal_lm`, `00_check_special_tokens.py`, `02_run_sft.py`, the judge in `05b_judge_eval.py`). vLLM gets a local snapshot at the pinned SHA (`local_snapshot`). The judge no longer stops when `prometheus_revision` is null.
- **Regression guard:** fixed 0 | broke 0 | pre-existing 0. Collected 61 → 66 (5 new tests in `tests/test_revisions.py`, Hub faked, no network). mypy back to the 2 pre-existing errors after 1 typing fix. `model_info`/`sha` checked in huggingface_hub 1.33.0 source; the locked 2.6.0 is covered by the `.venv` run.
- **Files modified:** src/model_utils.py, src/inference.py, src/tracking.py (nosec comment text only), scripts/00_check_special_tokens.py, scripts/02_run_sft.py, scripts/05b_judge_eval.py, configs/*.yaml, tests/test_revisions.py, pyproject.toml (marker text), docs/TESTING_GUIDE.md (new)

## [2026-12-08 13:30] SFT would crash on the pod: TRL fused LM head versus PEFT trainable tokens (P2-4)
- **Severity / Confidence:** Critical / Confirmed
- **Evidence:** first run of `tests/test_smoke_tiny_model.py` in the locked `.venv` (trl 1.19.0, peft 0.22.0): `AttributeError: 'TrainableTokensWrapper' object has no attribute 'bias'` at `peft/utils/other.py:455`. TRL's SFTTrainer always calls the model with `fused_lm_head=True`, and `_fused_forward` (`trl/trainer/utils.py`) reads `lm_head.weight` and `lm_head.bias` directly, so trainable tokens on `lm_head` crash and could never train the output rows. The old conda env could not run this test (trl 0.9.6), which is why it surfaced only now.
- **Fix applied (user chose option B):** `src/model_utils.special_token_peft_kwargs`: trainable tokens on `embed_tokens`, full `lm_head` in `modules_to_save`. Tiny-model experiment: option A (input rows only) trains but leaves the lm_head `<|eot_id|>` row unchanged; option B trains it. The smoke test now uses the production kwargs and asserts that the row changes and survives `merge_and_unload`. Cost by arithmetic: about +6.3 GB GPU memory in SFT and about 5.8 GB per SFT checkpoint; `docs/RUNPOD_GUIDE.md` volume raised from 120 GB to 150 GB.
- **Regression guard:** in `.venv`: before 1 failed / 65 passed; after 75 passed (66 + 9 new). A second failure after the fix was a fixture artefact: transformers' `StopStringCriteria` probes the vocab with `"abcdef"`, which the tiny word-level tokenizer mapped to `[UNK]`; the word was added to the fixture. Llama-3's byte-level tokenizer has no such gap.
- **Files modified:** src/model_utils.py, scripts/02_run_sft.py, tests/test_smoke_tiny_model.py, docs/RUNPOD_GUIDE.md

## [2026-12-08 13:30] MLflow no-op test depended on the caller's environment
- **Severity / Confidence:** Low / Confirmed
- **Evidence:** `smoke_test.sh` sets `MLFLOW_DISABLE=0`; `conftest.py` uses `setdefault`, so `test_tracking_noop_when_disabled` saw MLflow enabled and failed (`assert <ActiveRun> is None`).
- **Fix applied:** the test sets `MLFLOW_DISABLE=1` itself with `monkeypatch`.
- **Regression guard:** `tests/test_pipeline_parts.py` 9 passed with `MLFLOW_DISABLE=0`, including the MLflow run-resume test (first time it ran).
- **Files modified:** tests/test_pipeline_parts.py

## [2026-12-08 13:30] Hugging Face token loaded without typing it (user request)
- **Severity / Confidence:** Medium / Confirmed
- **Evidence:** `run_pipeline.sh` required `HF_TOKEN` in the environment; on a laptop that pushes users to type it on a command line (shell history per `man bash`, HISTCONTROL). `.env` was mode 664.
- **Fix applied:** `src/hf_auth.py`: `HF_TOKEN` env, then the `hf auth login` file (`huggingface_hub.get_token`), then `.env` parsed by python-dotenv `dotenv_values` and refused unless mode 600. `run_pipeline.sh` calls it only when `HF_TOKEN` is unset; a `.env` token travels through a `$(...)` pipe only. Script edit approved by the user after the personal-data guard paused it; checked with `bash -n` only, never run with the real token.
- **Regression guard:** 9 new tests in `tests/test_hf_auth.py` (fake tokens): order, mode 644/664/640 refused, `.env` not executed, messages never contain the token.
- **Files modified:** src/hf_auth.py, scripts/run_pipeline.sh, tests/test_hf_auth.py, README.md, docs/TESTING_GUIDE.md

## [2026-12-08 13:30] Quality-gate hook block: 5 bandit Low in src, 236 gitleaks hits in .venv
- **Severity / Confidence:** Low / Confirmed
- **Evidence:** bandit B311 at the 4 seeded `random.Random(seed)` calls (data sampling, not security) and B105 on the `"<|eot_id|>"` token string. gitleaks: 236 of 237 hits in `.venv/lib` (201 in `license_expression`, PEM header strings in `cryptography` and `google-auth`), all third-party code from `uv.lock`.
- **Fix applied:** line-scoped `nosec B311` / `nosec B105` with the reason on the line above. `.gitleaks.toml`: default rules plus an exclusion of `.venv/` only; gitleaks loads it automatically (observed 237 → 1). `.env` deliberately not excluded. Also fixed the 2 pre-existing mypy errors in `metrics.kappa_bootstrap_ci` (variable rename, behaviour unchanged).
- **Regression guard:** bandit `src` exit 0; mypy `src` clean; 75 passed in `.venv`.
- **Files modified:** src/data_formatting.py, src/dspy_program.py, src/preferences.py, src/generation.py, src/metrics.py, .gitleaks.toml
- **Note:** the hook asks for entries in `Developer_Log.md`, which is the Coder agent's file; they are logged here.

## Residual items (not fixed)
- pip-audit: `diskcache 5.6.3`, PYSEC-2026-2447. Pulled in only by `dspy 3.5.0`; 5.6.3 is the latest release, so no fix exists. The exploit needs write access to the DSPy cache directory (pickle load). Medium in general, Low on a single-user pod. Risk accepted by the user on 2026-12-08.
- gitleaks: 1 hit, `.env:5`. This is the user's chosen token store (untracked, gitignored, now mode 600). Not excluded from gitleaks on purpose, so an accidental commit would still be caught. Keep it off the pod volume.
- 2 ruff findings in untouched pre-existing code (10_judge_calibration.py). Low. (The 2 mypy errors are fixed.)
- Error analysis on v2 outputs has to wait for the pod run. `results/test/error_sample.csv` is generated for it.

## 2026-12-08: README rewritten to match the v2 implementation

- **Severity / Confidence:** High / Confirmed. The old README showed v1 headline numbers (97.7% DPO reward accuracy on training pairs, "1,800 pairs", Zephyr RLAIF labels), scripts that are now in `scripts/legacy/` (`05_llm_judge_eval.py`, `generate_data_RLAIF.py`, `run_*.sh`), illustrative side-by-side outputs that were never generated, "Code: MIT" with no LICENSE file, and FinQA as CC BY 4.0 (the dataset is MIT; CC BY 4.0 covers the paper).
- **Evidence:** `configs/*.yaml`, `src/preferences.py` (4 rule-based pair types), `src/data_formatting.py:68` (3 unanswerable types), `scripts/run_pipeline.sh` (stages), `src/evaluation.py` (metrics), `src/stats.py` (2,000-resample percentile bootstrap), pytest collection (75), HF Hub API (both v1 adapters public), FinQA LICENSE file and Llama 3 license section 1.b (read by the research agent on 2026-12-08).
- **Fix applied:** README structure follows the Papers with Code ML Code Completeness Checklist (requirements, training, evaluation, models, results with commands), GitHub "About READMEs" (what, why, getting started, help, maintainer), and model card sections (intended use, out-of-scope use, limitations, evaluation data and metrics). v1 numbers are kept only in a labelled "superseded" section, with both reasons the v1 DPO run is invalid. "Built with Meta Llama 3" and the Llama 3 notice were added (license 1.b.i, 1.b.iii). The writing guide was applied (0 em-dashes, sentence-case headers, digits).
- **Regression guard:** not applicable (documentation only). Anchors and linked files checked by script.
- **Files modified:** README.md
- **Open:** `docs/` is in `.gitignore`, so the 3 linked guides will not exist on GitHub. No LICENSE file. The Hub DPO card tags the raw base as `base_model`.

## 2026-12-08: README shortened; private docs removed

- **Severity / Confidence:** Medium / Confirmed (user request). The README linked 3 guides in the private, gitignored `docs/` folder and was too dense (about 300 lines).
- **Fix applied:** cut to 89 lines. Removed every `docs/` reference, the stage table, the DSPy metric table, the repo tree and the long postmortem; the v1 summary is kept to 1 paragraph. Structure follows the Papers with Code checklist, GitHub "About READMEs" and model-card sections. Following the AI Engineering material (Huyen; aie-book repo and chapter summaries, read 2026-12-08): evaluation criteria come before methods and data, the deterministic metric is primary, the judge model is named and pinned, and a judge limitation is stated. The aie-book pattern of moving detail into separate docs was not applied, because the user keeps `docs/` private.
- **Regression guard:** not applicable (documentation only). 0 em-dashes, 0 `docs/` references.
- **Files modified:** README.md

## 2026-12-08: README quick start missing the clone step

- **Severity / Confidence:** Low / Confirmed (user report). The quick start began with the environment step, so a new reader had no repo to run it in.
- **Fix applied:** added `git clone https://github.com/mnguegnang/Model_alignment_FinQA.git` and `cd Model_alignment_FinQA` (URL from `git remote -v`). Every file the quick start uses is tracked by git (checked with `git ls-files`).
- **Files modified:** README.md
