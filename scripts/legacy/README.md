# Legacy scripts

Kept for reference only; the pipeline does not call them. They use the v1 prompt
format, download FinQA from the moving `main` branch, and (RLAIF) label preferences
with Zephyr-7B. Replaced as follows:

| Legacy | Replacement | Plan item |
|---|---|---|
| `generate_data_RLAIF.py`, `gen_data_RLAIF.sh` | `scripts/01_build_preference_pairs.py` | P2-3 |
| `05_llm_judge_eval.py` | `scripts/05_generate_responses.py` + `scripts/05b_judge_eval.py` | P0-2, P0-5 |
| `run_sft.sh`, `run_dpo.sh`, `run_eval.sh` | `scripts/run_pipeline.sh` | P0-6 |
| `run_dpo.py`, `03_run_dpo.py.backup`, `utils_legacy.py` | `scripts/03_run_dpo.py` | — |
