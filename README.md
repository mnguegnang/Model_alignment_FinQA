# Financial model alignment: SFT and DPO on Llama-3-8B for FinQA

This repo fine-tunes `meta-llama/Meta-Llama-3-8B` to answer numerical questions over financial reports (FinQA) and to refuse when the report lacks the answer. Training has 2 stages: supervised fine-tuning (SFT), then direct preference optimization (DPO). Answers are scored by executing the model's program against FinQA's gold answers.

> **Status (2026-12-08).** The v2 pipeline is implemented and passes 75 CPU tests. It has not been run on a GPU yet, so there are no v2 results.

## Why

A base LLM given a financial report invents numbers when the data is missing. In finance a confident wrong answer costs more than a refusal. But a model trained to refuse can start refusing everything. So this project measures both errors: fabricated answers and false refusals.

## How it works

```mermaid
graph LR
    A["Llama-3-8B"] --> B["SFT<br/>evidence ids + program<br/>15% refusal examples"]
    B --> G{"Dev gate"}
    G --> C["Preference pairs<br/>labelled by rule"]
    C --> D["DPO<br/>fresh LoRA on SFT-merged model"]
    D --> E["Evaluation<br/>FinQA test + unanswerable set"]
```

- **The model writes a FinQA program, and an executor computes the answer.** The executor reproduces the gold answer on all 8,281 gold programs in FinQA.
- **Preference pairs are labelled by rule, with no LLM annotator.** FinQA gives the gold answer, program and evidence, so each candidate can be checked. The rules prefer a correct answer over a wrong one, a grounded answer over one citing absent numbers, a refusal over a fabrication on an unanswerable question, and an answer over a false refusal.
- **Unanswerable questions come in 3 types:** gold evidence deleted, a period the report does not cover, and a question paired with another filing.
- **A gate on the dev set stops the run before DPO** if the SFT model rambles past its answer or refuses more than 3% of answerable questions.

## Evaluation

| | |
|---|---|
| Criteria | Correct answers, no fabricated numbers, refusal only when the report lacks the answer |
| Primary metric | Execution exact match against FinQA's gold answer (deterministic) |
| Faithfulness metrics | Refusal recall on unanswerable questions, false refusal rate, ungrounded number rate |
| Data | Full FinQA test split (1,147 questions) plus 300 unanswerable questions. The dev split is used only for gates and tuning |
| Uncertainty | 95% bootstrap confidence intervals over test items; paired bootstrap and McNemar's test between models |
| LLM judge | Optional and secondary: `prometheus-eval/prometheus-7b-v2.0`, pinned to a commit. Its scores count only after agreement with human labels reaches Cohen's kappa of at least 0.4 |

## Results

**v2:** pending the GPU run. Results will be in `results/test/summary.csv` and `results/test/paired.csv`.

**v1 (April 2026, superseded):** on 100 test questions, SFT and SFT+DPO scored 61 and 62 exact matches (re-scored with the executor). The v1 DPO run is not valid evidence of alignment. Generation lacked the `<|eot_id|>` stop token, and that bug corrupted its preference data: 1,645 of 1,647 preferred answers had runaway text, and there were no refusal pairs. v2 fixes both.

## Quick start

Requirements: 1 GPU with at least 40 GB for bf16 (a 24 GB GPU needs 4-bit DPO), about 150 GB of disk, [uv](https://docs.astral.sh/uv/), and access to the gated [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) repo.

```bash
git clone https://github.com/mnguegnang/Model_alignment_FinQA.git
cd Model_alignment_FinQA
uv sync --frozen               # environment from uv.lock
bash scripts/smoke_test.sh     # CPU tests, including a checkpoint/resume test
bash scripts/run_pipeline.sh   # full pipeline; run in tmux
```

The Hugging Face token is read from `HF_TOKEN`, a `hf auth login` session, or a `.env` file with mode 600. Do not type it on the command line.

If the run stops, run `run_pipeline.sh` again. Finished stages are skipped and the current one resumes from its last checkpoint. Each stage logs to MLflow (`mlflow.db`). Hyperparameters are in `configs/`.

Optional scripts: `08_dspy_optimize.py` (DSPy prompt optimisation with nested cross-validation) and `09`/`10` (human labels and judge calibration).

## Models

The adapters on the Hugging Face Hub, [llama3-8b-finqa-sft](https://huggingface.co/G-Maxime-N/llama3-8b-finqa-sft) and [llama3-8b-finqa-dpo](https://huggingface.co/G-Maxime-N/llama3-8b-finqa-dpo), are from v1. Do not use the DPO adapter as an aligned model. v2 adapters will be published after evaluation.

## Intended use and limitations

For research on faithful numerical QA over a supplied document. Not for financial advice or any decision made without a human check.

- Tested only on FinQA-style inputs: English, US annual reports.
- 1 training seed, so the confidence intervals do not cover training variance.
- Unanswerable questions are synthetic edits of FinQA items.
- The grounding check finds numbers absent from the context, but not a real number used in the wrong place.
- Judge scores depend on the judge model and prompt. They are not comparable with scores from a different judge.

## References

- Chen et al. (2021). [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://arxiv.org/abs/2109.00122).
- Rafailov et al. (2023). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Kim et al. (2024). [Prometheus 2](https://arxiv.org/abs/2405.01535).
- Khattab et al. (2023). [DSPy](https://arxiv.org/abs/2310.03714).

## License

Built with Meta Llama 3.

- Base model and adapters: [Meta Llama 3 Community License](https://www.llama.com/llama3/license/). Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
- FinQA dataset: [MIT](https://github.com/czyssrs/FinQA/blob/main/LICENSE), Copyright (c) 2021 Zhiyu Chen.
- Code in this repo: no license file yet.

Maintainer: G-Maxime-N. Questions: GitHub issues.
