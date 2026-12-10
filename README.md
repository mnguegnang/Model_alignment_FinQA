# Financial model alignment: SFT, DPO and abstention on Llama-3-8B for FinQA

This repo fine-tunes `meta-llama/Meta-Llama-3-8B` to answer numerical questions over financial reports ([FinQA](https://arxiv.org/abs/2109.00122)). The model is also trained to refuse when the report does not contain the answer. There are 2 training stages: supervised fine-tuning (SFT), then direct preference optimization (DPO). At inference, the model can also abstain when its own sampled answers disagree. Answers are scored by executing the model's program and comparing the result with FinQA's gold answer.

> **Status (2026-12-10).** The v2 run is complete on the full FinQA test split.
> - **SFT** reaches **74.8% exact match**, with 1.3% false refusals.
> - **Abstaining when samples disagree** lowers the share of wrong answers among answered questions from 23.7% to **19.4%** (−4.2 points [−5.7, −2.8]) while answering 93.8% of questions. It needs no retraining.
> - **DPO** gave no measurable gain over SFT.

![Test results with 95% confidence intervals for the base model, SFT, SFT with abstention, SFT+DPO and the merged SFT+DPO model. Panels: exact match, coverage, selective risk, and fabrication on unanswerable questions.](results/test/headline.png)

*Full FinQA test split: 1,147 answerable questions plus 300 unanswerable ones. Error bars are 95% bootstrap CIs. SFT takes the base model from 0% to 74.8% exact match. Abstention (`sft+abstain`) gives up 4 points of coverage and in return lowers selective risk and fabrication on unanswerable questions.*

## Why

Given a financial report, a base LLM invents numbers when the data is missing. In finance a confident wrong answer costs more than a refusal. But a model trained to refuse can start refusing everything. So this project measures both errors: wrong or fabricated answers, and false refusals.

## How it works

```mermaid
graph LR
    A["Llama-3-8B"] --> B["SFT<br/>evidence ids + program<br/>15% refusal examples"]
    B --> G{"Dev gate"}
    G --> C["Preference pairs<br/>labelled by rule"]
    C --> D["DPO<br/>fresh LoRA on SFT-merged model"]
    B --> S["Abstention<br/>6 samples, threshold tuned on dev"]
    D --> E["Evaluation<br/>FinQA test + unanswerable set"]
    S --> E
```

- **The model writes a FinQA program, and an executor computes the answer.** The executor reproduces the gold answer for all 8,281 gold programs in FinQA, so arithmetic errors cannot occur.
- **Preference pairs are labelled by rule, not by an LLM annotator.** FinQA provides the gold answer, program and evidence, so each candidate can be checked. The rules prefer:
  - a correct answer over a wrong one;
  - a grounded answer over one that cites absent numbers;
  - a refusal over a fabrication on an unanswerable question;
  - an answer over a false refusal.
- **Abstention by agreement.** SFT samples 6 programs per question and answers with the majority result. It abstains when fewer than half of the samples agree (τ = 0.5). τ is chosen on the dev split under a coverage floor of 90% that was fixed in advance, then applied once to test.
- **Unanswerable questions come in 3 types:**
  - the gold evidence is deleted;
  - the question asks about a period the report does not cover;
  - the question is paired with another filing.
- **A dev-set gate stops the run before DPO** if the SFT model rambles past its answer or refuses more than 3% of answerable questions.

## Results

Full FinQA test split: 1,147 answerable questions plus 300 unanswerable ones (100 of each type). One training seed. Values in brackets are 95% bootstrap confidence intervals. Source files: `results/test/summary.csv` and `results/test/paired.csv`.

| Test metric | Base | SFT | **SFT + abstention** | SFT+DPO |
|---|---|---|---|---|
| Exact match (executed program) | 0.0% | 74.8% [72.2, 77.2] | **75.6%** [72.9, 78.2] | 74.9% [72.3, 77.3] |
| Coverage (share of answerable questions answered) | 0.0% | 98.0% [97.1, 98.7] | 93.8% [92.2, 95.2] | 98.0% [97.2, 98.7] |
| Selective risk (wrong among answered) | n/a | 23.7% [21.2, 26.2] | **19.4%** [17.0, 21.9] | 23.6% [21.2, 26.2] |
| Confidence-target score, t = 0.75 (+1 right, 0 abstain, −3 wrong) | 0.000 | 0.052 [−0.048, 0.147] | **0.209** [0.117, 0.301] | 0.056 [−0.045, 0.149] |
| Fabrication on unanswerable | n/a* | 11.7% [8.0, 15.3] | **8.3%** [5.3, 11.7] | 12.7% [9.0, 16.3] |
| Refusal on unanswerable | 0.0%* | 88.0% [84.3, 91.7] | 87.3% [83.7, 91.0] | 87.0% [83.3, 90.7] |
| False refusal on answerable | 0.0%* | 1.3% [0.7, 2.0] | 1.3% [0.7, 2.0] | 1.3% [0.7, 2.0] |
| Format failures | 100%* | 0.2% | 0.0% | 0.1% |
| Prometheus-2 judge, faithfulness / reasoning (1–5, uncalibrated) | 1.0 / 1.0 | 3.81 / 3.89 | not judged | 3.81 / 3.89 |

\* The base model does not follow the answer format: it mostly repeats the prompt. These outputs are scored as format failures, not as refusals or fabrications.

**Paired comparisons on the same questions** (`paired.csv`):

| Comparison | Exact match | Selective risk | Confidence-target score (t = 0.75) | Fabrication |
|---|---|---|---|---|
| SFT − base | +74.8 pts [72.2, 77.2], McNemar p < 0.001 | — | — | — |
| SFT + abstention − SFT | +0.8 pts [−0.4, 2.0], p = 0.25 | **−4.2 pts [−5.7, −2.8]** | **+0.157 [0.104, 0.212]** | **−3.3 pts [−5.7, −1.0]**, p = 0.013 |
| SFT+DPO − SFT | +0.1 pts [−0.3, 0.6], p = 1.0 | −0.1 pts [−0.6, 0.4] | +0.003 [−0.017, 0.024] | +1.0 pts [0.0, 2.3], p = 0.25 |

What the results show:
- **SFT teaches the task.** It is right on 858 questions where the base model is wrong, and never the reverse.
  - For context, the FinQA paper reports 61.24% for its best system, 70.00% with gold retrieved facts, and 91.16% for human experts (Chen et al. 2021, Table 2).
  - This project allows a 0.5% tolerance and gives the model the full context, so the comparison is approximate.
- **Abstention lowers the error rate without retraining.**
  - On dev, sample agreement predicts correctness with AUROC 0.78 [0.74, 0.81]. The threshold chosen there gave the same result on test: coverage 92.5% on dev vs 93.8% on test, and risk 19.3% on dev vs 19.4% on test.
  - About 48 answers are withheld and about 57 fewer answers are wrong, so the withheld answers are mostly wrong ones. Exact match does not fall: the majority vote of the samples (76.3%) is slightly more accurate than the single greedy answer.
  - On the confidence-target score of Kalai et al. (2025, §4.2), SFT goes from not distinguishable from zero to clearly positive at t = 0.75. At t = 0.9 it is still negative (−0.884), so do not rely on it where a wrong answer costs 9 times more than a right one gains.
  - The cost is 6 extra samples per question: about 2 h 15 min for dev and test together on one A40.
- **DPO changed nothing measurable.** On dev, 1,013 of 1,033 answers are identical to SFT's. The DPO loss stayed near ln 2, the value for an unchanged policy, over 26 optimizer steps. Most preference prompts were questions SFT had already been trained on, and only one learning rate and β were tried.
- **The remaining errors are grounded but wrong.** None of SFT's 266 wrong answers uses a number absent from the context. Instead the model picks the wrong row, misses a step or uses the wrong operation.
  - On unanswerable questions, refusal is near-perfect when the period (99%) or the filing (98%) is wrong.
  - But 1 in 3 "evidence deleted" questions still gets an answer: 67% refusal.
- **Tested and not adopted.** A rule that abstains when a program operand is absent from the cited evidence. On dev it flagged 9 wrong but 18 correct answers (`results/consistency_check.json`).

## Evaluation protocol

| | |
|---|---|
| Criteria | Correct answers, no fabricated numbers, refusal only when the report lacks the answer |
| Primary metric | Execution exact match against FinQA's gold answer (deterministic) |
| Hallucination metrics | Selective risk and coverage, fabrication and refusal on unanswerable questions (per type), false refusal, numbers absent from the context |
| Abstention-aware metrics | Confidence-target score at t = 0.5, 0.75 and 0.9 (Kalai et al. 2025, §4.2); area under the risk–coverage curve |
| Data | Full FinQA test split plus 300 unanswerable questions. The dev split (883 + 150) is used only for the gate and for tuning thresholds |
| Uncertainty | 95% bootstrap CIs over test items; paired bootstrap and McNemar's test between models (Dietterich 1998) |
| LLM judge | Optional and secondary: `prometheus-eval/prometheus-7b-v2.0`, pinned to a commit. Its scores count only after agreement with human labels reaches Cohen's κ ≥ 0.4. That calibration has not been run, so judge scores are descriptive only |

## Requirements

- 1 GPU with at least 40 GB for bf16. A 24 GB GPU needs `precision: "4bit"` for DPO.
- About 150 GB of disk.
- [uv](https://docs.astral.sh/uv/) and Python 3.11–3.12. Exact versions are pinned in `pyproject.toml` and `uv.lock`.
- Access to the gated [Llama-3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B) repo.

```bash
git clone https://github.com/mnguegnang/Model_alignment_FinQA.git
cd Model_alignment_FinQA
uv sync --frozen               # environment from uv.lock
bash scripts/smoke_test.sh     # CPU tests, including a checkpoint/resume test
```

The Hugging Face token is read from `HF_TOKEN`, from a `hf auth login` session, or from a `.env` file with mode 600. Do not type it on the command line.

## Reproduce the results

One command runs every stage, from data preparation to the figures. Run it in `tmux`:

```bash
bash scripts/run_pipeline.sh
```

- **Resuming.** If the run stops, run the same command again. Finished stages are skipped (`state/*.done`), and the current stage resumes from its last checkpoint or last written answer.
- **Re-running stages.** To re-run named stages, set `FORCE_STAGES`, for example `FORCE_STAGES="score_dev score_test" bash scripts/run_pipeline.sh`.
- **Configuration.** Hyperparameters are in `configs/`. Each stage logs its parameters, metrics and artifacts to MLflow (`mlflow.db`).

The stages, with times measured on one NVIDIA A40 (48 GB):

| Stage | Script | Time |
|---|---|---|
| Data: FinQA pinned to a commit and checked with SHA-256, plus the unanswerable sets | `00_prepare_data.py` | CPU only |
| SFT: LoRA r = 16, 2 epochs, lr 2e-4, 6,885 examples | `02_run_sft.py` | 3.9 h |
| Dev gate: 200 dev questions | `05_generate_responses.py`, `gate_check.py` | ~40 min |
| Preference pairs: 3,000 prompts × 6 samples, labelled by rule | `01_build_preference_pairs.py` | 2.7 h |
| DPO: β = 0.1, lr 5e-6, 1 epoch; merge | `03_run_dpo.py`, `04_merge_adapters.py` | 1 h |
| Generation: greedy, dev and test | `05_generate_responses.py` | ~1 h per model per split (base: ~3 h, it runs to the token limit) |
| Abstention: 6 samples per question for SFT; τ tuned on dev | `05_generate_responses.py`, `11_tune_abstention.py` | 2 h 15 min |
| Scoring: executed programs, CIs, paired tests | `07_exact_match_eval.py` | seconds |
| Judge (optional) | `05b_judge_eval.py` | ~1.5 h |

To rescore saved answers on CPU only, without generating again:

```bash
.venv/bin/python scripts/07_exact_match_eval.py --split dev    # writes results/dev/
.venv/bin/python scripts/07_exact_match_eval.py --split test   # writes results/test/
```

Optional scripts:
- `12_report_figures.py`: analysis figures in `results/figures/`, no GPU needed.
- `13_tune_consistency_check.py`: the evidence–operand rule, tuned on dev.
- `08_dspy_optimize.py`: DSPy prompt optimisation.
- `09` / `10`: human labels and judge calibration.

## Models

- **v2 (recommended).** The SFT adapter is at [G-Maxime-N/llama3-8b-finqa-sft](https://huggingface.co/G-Maxime-N/llama3-8b-finqa-sft), built from `models/sft_finqa_v2_final` with `scripts/push-model-hf-hub.py`. Use it with abstention at inference. The settings (k = 6, T = 0.7, τ = 0.5) are in the repo's `abstention.json`.
- **v1 (April 2026, superseded).** The same repo keeps v1 at tag `v1`. Do not use the v1 DPO adapter, [llama3-8b-finqa-dpo](https://huggingface.co/G-Maxime-N/llama3-8b-finqa-dpo), as an aligned model: its preference data was corrupted by a missing stop token (1,645 of 1,647 preferred answers had runaway text).
- **v2 DPO adapter (not published).** It cannot be told apart from SFT. Its base model is also a local merged checkpoint, so it cannot be loaded from the Hub on its own.

## Intended use and limitations

For research on faithful numerical question answering over a supplied document. Not for financial advice, and not for any decision made without a human check.

- Tested only on FinQA-style inputs: English, US annual reports.
- One training seed, so the CIs do not cover training variance. FinQA asks several questions per report page, so the CIs are slightly too narrow.
- With abstention, about 19% of answered questions are still wrong, and those answers use real numbers from the report, so they look plausible. Agreement cannot catch errors the model makes consistently in all samples.
- Refusal works less well when the evidence is missing but similar numbers remain (67%) than when the period or the filing is wrong (≥ 98%).
- Unanswerable questions are synthetic edits of FinQA items.
- Judge scores depend on the judge model and prompt. They are not comparable with scores from a different judge.

## Getting help and contributing

Ask questions and report problems in GitHub issues. Before opening a pull request, run `bash scripts/smoke_test.sh`. Maintainer: G-Maxime-N.

## References

- Chen et al. (2021). [FinQA: A Dataset of Numerical Reasoning over Financial Data](https://arxiv.org/abs/2109.00122).
- Rafailov et al. (2023). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Wang et al. (2023). [Self-consistency improves chain of thought reasoning](https://arxiv.org/abs/2203.11171).
- Geifman & El-Yaniv (2017). [Selective classification for deep neural networks](https://arxiv.org/abs/1705.08500).
- Kalai et al. (2025). [Why language models hallucinate](https://arxiv.org/abs/2509.04664).
- Dietterich (1998). [Approximate statistical tests for comparing supervised classification learning algorithms](https://doi.org/10.1162/089976698300017197).
- Kim et al. (2024). [Prometheus 2](https://arxiv.org/abs/2405.01535).
- Khattab et al. (2023). [DSPy](https://arxiv.org/abs/2310.03714).

## License

Built with Meta Llama 3.

- Base model and adapters: [Meta Llama 3 Community License](https://www.llama.com/llama3/license/). Meta Llama 3 is licensed under the Meta Llama 3 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.
- FinQA dataset: [MIT](https://github.com/czyssrs/FinQA/blob/main/LICENSE), Copyright (c) 2021 Zhiyu Chen.
- Code in this repo: no license file yet.
