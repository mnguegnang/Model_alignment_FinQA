# Improvement Plan — Reliability, Response Quality, Hallucination Reduction

Written 2026-11-15 against commit `fd3c959`. This document is self-contained: an implementer with access to the repository can act on it without any other context.

## 0. How to read this document

Every claim carries one of three evidence labels:

- **[CODE]** — read directly in this repository; file and line are given.
- **[MEASURED]** — computed for this plan on the repository's own artifacts (`results/*.csv`) and the public FinQA splits. The method is given in Appendix A so the number can be reproduced.
- **[SOURCE]** — taken from an external primary source; the link and the location inside the source (section, table, heading) follow the claim.

Anything else is marked **[HYPOTHESIS]** and comes with the check that would confirm or refute it. Do not treat a hypothesis as a fact when implementing; run its check first.

Every [SOURCE], [CODE] and [MEASURED] claim was re-checked independently after writing (sources opened at the cited location, code read at the cited lines, measurements recomputed with separate code). The claim-by-claim ledger is in `IMPROVEMENT_PLAN.factcheck.md`; its corrections are applied here.

Expected gains are stated only where they were measured. All measurements use n = 100 test samples per model, so they are directional (see P0-2).

Items are ordered by priority. P0 makes the numbers trustworthy, P1 needs no retraining, P2 changes training data, P3 is architectural. Section 6 gives the implementation order and Section 7 lists things that were checked and need no work.

## 1. Where the project stands

1. **All committed model outputs predate the July 2026 fixes.** [CODE] The `exact_match_*` files were committed on 2026-08-02, but they only re-score the April generations: `results/eval_responses.csv` was last committed on 2026-04-28 (`git log -- results/eval_responses.csv`), has no `question_type` column and holds 300 rows (100 answerable × 3 models). `results/exact_match_summary.csv` shows `runaway_rate` 100% for SFT and SFT+DPO. The adapters in `models/` were trained with the old code and the old preference data. `Project_Notes.md` (lines 289–292) lists the re-run as pending.
2. **Refusal behaviour has never been measured or trained.** [CODE] `data/finqa_dpo_dataset_rlaif.jsonl` has 1,647 rows and none has a refusal as `chosen`. The committed evaluation has no unanswerable split. The README's Type 2 example is the target behaviour only.
3. **The headline "1% hallucination" covers one narrow failure.** [CODE] `grounding_report` in [src/metrics.py:400-415](src/metrics.py#L400-L415) flags a response only when a number cited in `<thought>` is absent from the prompt. It does not see a wrong answer built from real numbers, a wrong row, or a fabricated answer to an unanswerable question.
4. **What the SFT model actually gets wrong** [MEASURED, SFT, n = 100, answerable only]:

| Failure | Share | Seen by current "hallucination" metric |
|---|---|---|
| Final answer wrong, delivered without any hedge | 53% | No (1 of 53 flagged) |
| ...of which the program is right and only the arithmetic is wrong | 12% | No |
| ...of which program and answer are both wrong | 41% | No |
| Cited evidence keys (`table_k`/`text_k`) differ from the gold set | 77% | No |
| A cited number is absent from the context | 1% | Yes |

The plan below targets the rows the metric cannot see, because that is where the hallucinations are.

## 2. P0 — make the measurements valid before changing the model

### P0-1. Fix the gold-program join, which breaks on the next evaluation run

**Problem.** [CODE] [scripts/05_llm_judge_eval.py:368](scripts/05_llm_judge_eval.py#L368) stores `sample_id = i`, the position in the *seeded-shuffled* sample (shuffle at lines 73–75). [scripts/07_exact_match_eval.py:135-138](scripts/07_exact_match_eval.py#L135-L138) then maps `sample_id` to the *positional* index of the raw test split. The two only agree for the old, unshuffled response file. After a re-run, every gold program is joined to the wrong question and `program_accuracy` is silently wrong. [MEASURED] The old file does match positionally (100/100 prompts), which is why the bug has not shown yet.

**Change.** In `load_test_samples`, carry FinQA's own `id` field, the split index, `gold_program` and `gold_inds` keys into each item and write them to `eval_responses.csv`. In `07`, join on `id` and fail loudly if any answerable row has no gold program. Remove the positional fallback.

**Accept when** a unit test builds a shuffled sample and asserts that every row's `gold_program` equals the program of the FinQA record with the same `id`.

### P0-2. Evaluate on the whole test split and compare models with paired statistics

**Problem.** [CODE] `test_set_size: 100` in [configs/eval_config.yaml:14](configs/eval_config.yaml#L14). [SOURCE] The FinQA test split has 1,147 examples (Chen et al. 2021, §4.4, <https://arxiv.org/abs/2109.00122>). At n = 100 and 47% accuracy the binomial standard error is √(0.47·0.53/100) ≈ 5.0 points, so the 95% interval is about ±10 points, which matches the committed `[38, 57]`. At n = 1,147 it is about ±2.9 points. A 1% rate at n = 100 is a single example. No change of a few points can be detected at the current size.

**Change.**
- Set `test_set_size` to the full split (1,147) and `refusal_set_size` to at least 300. Deterministic scoring costs no GPU; only inference scales.
- **Change the sampling at the same time, or the refusal split disappears.** [CODE] `load_test_samples` draws unanswerable items from `pool[n:]`, the indices left over after the answerable sample ([scripts/05_llm_judge_eval.py:87-91](scripts/05_llm_judge_eval.py#L87-L91)). With n = 1,147 that slice is empty and the run continues with zero unanswerable items; only a print statement shows it. Draw the unanswerable set from its own seeded sample over all test indices and `assert made == refusal_set_size`.
- The three models answer the same questions, so report the per-example paired difference with a paired bootstrap, and McNemar's test for binary metrics. [SOURCE] Dietterich (1998), *Neural Computation* 10(7):1895–1923, <https://doi.org/10.1162/089976698300017197>, recommends McNemar's test for comparing two classifiers on one test set (abstract; §1, Question 3; procedure and its caveat in §3.1). Miller (2024), "Adding Error Bars to Evals", <https://arxiv.org/abs/2411.00640>, gives formulas for "measuring differences between two models, and planning an evaluation experiment" (abstract).
- Keep the Prometheus pass on a 150-sample subset if GPU time is short. It is the secondary metric.

**Accept when** `exact_match_summary.csv` reports n ≥ 1,147 answerable rows and ≥ 300 unanswerable rows per model, and a paired-difference column with CI for SFT vs SFT+DPO.

### P0-3. Report hallucination as a set of named rates

**Problem.** See Section 1, items 3 and 4. A single 1% figure hides the failures users would call hallucinations.

**Change.** Extend `score_row` and `summarize` in `07` to report, per model:

| Metric | Definition |
|---|---|
| `ungrounded_number_rate` | Current check, unchanged |
| `fabrication_on_unanswerable` | 1 − refusal recall on the unanswerable split |
| `wrong_answer_rate` | Answerable, answered, not matching `exe_ans` |
| `selective_risk` and `coverage` | Among answered questions, share wrong; share of questions answered |
| `evidence_precision` / `evidence_recall` | Cited evidence against `gold_inds` (after P2-1 makes evidence checkable) |
| `false_refusal_rate` | Already present |

Make `selective_risk` at a stated coverage the headline number. It penalises a confident wrong answer and rewards a correct abstention, which is the asymmetry the README states ("a confident wrong answer is worse than no answer").

**Accept when** all six appear in the summary CSV with bootstrap CIs and in the README table.

### P0-4. Repair the unanswerable split: about 7% of it is still answerable, and all of it is one easy type

**Problem A, label noise.** [CODE] `make_unanswerable` in [src/data_formatting.py:67-105](src/data_formatting.py#L67-L105) deletes the gold rows and sentences. [MEASURED] After deletion, every numeric operand of the gold program is still present elsewhere in the context for 80 of 1,147 test examples (7.0%) and 509 of 6,251 train examples (8.1%); at least one operand survives in 22.6% and 25.1%. FinQA reports often state a figure in both the table and the text. For those examples "refuse" is the wrong label, in the evaluation and in the DPO refusal pairs.

**Problem B, one easy type.** [SOURCE] Rajpurkar et al. (2018), SQuAD 2.0, <https://arxiv.org/abs/1806.03822>, abstract: earlier datasets "use automatically generated unanswerable questions that are easy to identify", and SQuAD 2.0 instead uses questions "written adversarially by crowdworkers to look similar to answerable ones". Deletion-only unanswerables are of the first kind: the model can learn "the row I expect is missing", and that does not transfer to the README's own Type 2 example (asking for a period the report does not cover).

**Change.**
1. In `make_unanswerable`, return `None` when all gold operands remain in the stripped context (reuse `context_number_set` and `is_grounded`). Apply the same filter in `generate_data_RLAIF.py` and `src/dspy_program.py`.
2. Add two harder generators and tag each item with `unanswerable_type`:
   - *entity or period swap*: replace the year or line item in the question with one that does not occur in the context (check with a string search);
   - *cross-document*: pair a question with the context of a different filing.
3. Report refusal recall per type.

With exact number matching and no unit rescaling the leak is 78 of 1,147 (6.8%) on test and 492 of 6,251 (7.9%) on train, so the finding does not depend on the rescaling rule.

**Accept when** the leak rate measured by the Appendix A method is 0% and the summary shows refusal recall for three types.

### P0-5. Give Prometheus 2 the prompt format it was trained on

**Problem.** [CODE] `_run_prometheus` in [scripts/05_llm_judge_eval.py:205-219](scripts/05_llm_judge_eval.py#L205-L219) tokenises the bare rubric string. [SOURCE] The model card, <https://huggingface.co/prometheus-eval/prometheus-7b-v2.0>, section "Prompt Format › Absolute Grading", builds the input with `conv = get_conv_template("mistral")`, sets a system message beginning "You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria", and states: "you should apply the conversation template of Mistral (not applying it might lead to unexpected behaviors)."

**Second problem, prompt length.** [CODE] The same function truncates from the right at `max_length=4096` (line 207), which would cut the closing `###Feedback:` cue. [MEASURED] With the Prometheus tokenizer itself, the longest prompt in the committed set is 4,028 tokens (Base rows) and 3,585 (SFT rows). The margin is about 70 tokens before the system message and the larger evaluation set of P0-2 are added.

**Change.** Wrap the prompt with the judge tokenizer's chat template (Mistral-Instruct format) and prepend the card's system message, in the way the card shows. Count tokens with the judge's own tokenizer, set `truncation=False`, and when a prompt exceeds the limit record the row as `judge_skipped` instead of scoring a cut prompt. Then run stage 6 (`09`, `10`) so the judge is kept only if κ ≥ 0.4, as the README already requires.

**Accept when** the judge parse-error count is 0, no prompt is truncated, the number of skipped rows is reported, and the calibration JSON exists.

### P0-6. Reproducibility guards

[CODE] The following are all true today and each one can change results without a code change:
- `requirements.txt` uses `>=` for everything except `peft`. The merged model's `generation_config.json` records `transformers_version: 5.6.2`, while the local environment has 4.45.2.
- FinQA is downloaded from the `main` branch at run time in five places (`02`, `05`, `07`, `generate_data_RLAIF.py`, `src/dspy_program.py`).
- The chat template is duplicated in `02_run_sft.py:80-87`, `03_run_dpo.py:114-121` and `generate_data_RLAIF.py:91-99` although `src/data_formatting.py` exports it.
- The test suites described in `Project_Notes.md` are not in the repository (no `tests/` directory is tracked).
- `scripts/run_pipeline.sh` skips `07_exact_match_eval.py` (the primary metric) and ends with an unconditional `git commit` and `git push` (lines 80–130).

**Change.** Pin exact versions from the training pod (`pip freeze`). Pin the FinQA URL to a commit hash and cache the files under `data/raw/` with a checksum. Import the template from `src`. Commit the tests under `tests/` and run them in `run_pipeline.sh` before any GPU stage. Add `07` to the pipeline and remove the automatic push.

## 3. P1 — inference-time changes, no retraining

### P1-1. Execute the predicted program; stop asking the model to do arithmetic

**Problem.** [CODE] The SFT target in [scripts/02_run_sft.py:32-38](scripts/02_run_sft.py#L32-L38) ends with `<answer>{exe_ans}</answer>`, and the evaluation reads the answer from that tag. The model must therefore compute, for example, `(153.7 − 139.9) / 139.9` in its head. [MEASURED] 3,410 of 6,125 numeric training answers have five or more decimals.

**Measured effect on the committed responses** [MEASURED, Appendix A]. Running the model's own `Reasoning Steps` program through a small interpreter and scoring that result:

| Model | Exact match, answer tag (today) | Exact match, executed program |
|---|---|---|
| SFT | 47 / 100 | 59 / 100 |
| SFT+DPO | 47 / 100 | 60 / 100 |

Typical repaired case: gold 0.09864, model wrote 0.09993, its program `subtract(153.7, 139.9), divide(#0, 139.9)` evaluates to 0.09864. The interpreter used here does not implement the table operations; two more samples per model use them, so a full interpreter can only add to these figures.

**Sources.**
- [SOURCE] This is how FinQA is meant to be solved. Chen et al. (2021), <https://arxiv.org/abs/2109.00122>, §3: the program "is executed to get the answer"; §5.1: FinQANet is "a retriever to first retrieve the supporting facts ... then a generator to generate the program to get the answer". Table 2 (§6.1): FinQANet (RoBERTa-large) reaches 61.24 execution accuracy and 58.86 program accuracy; human experts reach 91.16 and 87.49.
- [SOURCE] Chen et al. (2023), "Program of Thoughts Prompting", <https://arxiv.org/abs/2211.12588>. §1: "LLMs are very prone to arithmetic calculation errors, especially when dealing with large numbers". Abstract: computation "can be delegated to a program interpreter ... thus decoupling complex computation from reasoning and language understanding". Table 2, FinQA column: Codex chain-of-thought 40.4, Program-of-Thoughts 64.5; with self-consistency 44.4 and 68.1.

**Change.**
1. Add `src/finqa_executor.py`: a deterministic interpreter for the FinQA DSL (`add`, `subtract`, `multiply`, `divide`, `exp`, `greater`, `table_sum`, `table_average`, `table_max`, `table_min`, `#k` references, `const_*`). Validate it by executing every gold program in train, dev and test and asserting agreement with `exe_ans`. [MEASURED] The prototype agrees on 97 of the 97 non-table gold programs in the 100-sample set.
2. In `05` and `07`, define the final answer as the executed result. Keep the model's own `<answer>` as a logged diagnostic, and report its disagreement rate with the executor.
3. If the program does not parse or execute, treat the response as an abstention, not as an answer (feeds P1-4).
4. Follow up in P2-1 by removing the numeric answer from the SFT target.

**Accept when** the executor reproduces `exe_ans` on ≥ 99.5% of all gold programs (investigate every mismatch), and the summary reports both answer sources.

### P1-2. Remove `repetition_penalty` from every generation call

**Problem.** [CODE] `repetition_penalty=1.1` is set in [scripts/05_llm_judge_eval.py:174](scripts/05_llm_judge_eval.py#L174) and [scripts/generate_data_RLAIF.py:156](scripts/generate_data_RLAIF.py#L156). [SOURCE] Hugging Face `RepetitionPenaltyLogitsProcessor`, <https://huggingface.co/docs/transformers/main/en/internal/generation_utils>: for decoder-only models the penalised tokens include the prompt by default, and the class documents a `prompt_ignore_length` argument to "exclude the input prompt". The task here is to copy numbers from the prompt into the program. The penalty lowers the logit of exactly those tokens, and of any operand that must appear twice (`divide(#0, 139.9)` after `subtract(153.7, 139.9)`). Neither SFT nor DPO trains with this penalty, so it is also a train/inference mismatch.

[HYPOTHESIS] The size of the effect is unknown. Check: on 300 test prompts, compare program accuracy and `ungrounded_number_rate` with the penalty at 1.1 and at 1.0 (greedy both times).

**Change.** Set it to 1.0 (delete the argument) in both files. If loops reappear, use `prompt_ignore_length=input_ids.shape[-1]` through a custom `logits_processor`, as the linked documentation shows, never a penalty over the prompt. That argument exists in recent transformers only: [CODE] the local 4.45.2 signature is `(self, penalty: float)`, so confirm the pod's version first.

### P1-3. Close the remaining stop-token gaps

**Problem.** `src/generation.py` fixes the stop list for scripts that call `get_stop_token_ids`. Two paths bypass it.
- [CODE] `models/llama3-8b-finqa-dpo-merged/generation_config.json` contains `"eos_token_id": 128001`, `"do_sample": true`, `"temperature": 0.6`, and the tokenizer config has `eos_token: <|end_of_text|>`. The README (Stage 5, option A) serves this directory with vLLM for DSPy optimisation. [SOURCE] vLLM documentation, <https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/>, "Completions API", note marked Important: "By default, the server applies `generation_config.json` from the Hugging Face model repository if it exists." The same page lists `stop_token_ids` as a request parameter. The served model therefore has no `<|eot_id|>` (128009) stop unless the caller adds one, and any client that omits `temperature` samples at 0.6. The DSPy client is not affected by the second point: `configure_lm` sends `temperature=0.0` ([src/dspy_program.py:365](src/dspy_program.py#L365)).
- [HYPOTHESIS] The SFT model may not emit `<|eot_id|>` reliably at all. The committed responses continue with the word `assistant` straight after `</answer>`, which is the decoded header of a new turn. See P2-4 for a possible cause. Check: decode 200 generations with `skip_special_tokens=False` and count how many have `<|eot_id|>` directly after `</answer>`.

**Change.**
1. In `04_merge_adapters.py` and `ensure_sft_merged` (`03_run_dpo.py:34-61`), write `generation_config.eos_token_id = [128001, 128009]` and `do_sample = False`. `ensure_sft_merged` saves the plain base tokenizer (lines 55–56), so apply the chat template there before saving; the DPO-merged directory already ships it.
2. In `configure_lm` ([src/dspy_program.py:360-385](src/dspy_program.py#L360-L385)), pass `stop_token_ids=[128009]` and `stop=["</answer>"]` for local endpoints.
3. Add a `StoppingCriteria` on the string `</answer>` and on the refusal phrase, so generation halts there instead of being trimmed afterwards. Keep `truncate_response` as a second guard.
4. Keep reporting `runaway_rate`; it must be 0% after the re-run.

### P1-4. Constrain program operands to numbers that occur in the context

**Idea.** An ungrounded number is impossible if the decoder cannot emit one. [SOURCE] FinQANet's generator works this way. Chen et al. (2021), §5.1 "Program Generator": "The generated tokens come from 3 sources: 1) The input passage (retriever output) and the question tokens ... 2) The special tokens from the DSL, like the function names, predefined constants ... 3) The step memory tokens".

**Change.** Per example, build a pattern for the program line:

```
program := step (", " step)*
step    := OP "(" arg ", " arg ")"
OP      := add | subtract | multiply | divide | exp | greater | table_sum | table_average | table_max | table_min
arg     := <one of the number strings found in this context> | const_<k> | #<k> | <row name> | none
```

Enforce it during generation of the `Reasoning Steps:` line.
- Hugging Face path: `prefix_allowed_tokens_fn`, or a regex-guided library such as Outlines (Willard & Louf 2023, <https://arxiv.org/abs/2307.09702>).
- vLLM path: [SOURCE] <https://docs.vllm.ai/en/stable/features/structured_outputs/>, "Online Serving (OpenAI API)": supported options are `choice`, `regex`, `json`, `grammar`, `structural_tag`, passed as `extra_body={"structured_outputs": {"regex": ...}}`. The older `guided_*` fields were removed in v0.12.0 per the warning at the top of that page, so change the `vllm>=0.6.0` note in `requirements.txt` to a pinned version ≥ 0.12.

Build the number alternatives with `_NUMBER_RE` from `src/metrics.py` and include the common surface variants (`5,735` and `5735`).

**Limits to state in the README.** This guarantees grounded *operands*. It does not guarantee that the right operands were chosen; P2-1 and P3-1 address selection.

**Accept when** `ungrounded_number_rate` is 0 by construction and program accuracy does not drop against the unconstrained run (paired test, P0-2).

### P1-5. Abstain when sampled programs disagree

**Idea.** With answers produced by execution, agreement between samples is cheap to compute and exact. [SOURCE] Wang et al. (2023), "Self-Consistency Improves Chain of Thought Reasoning in Language Models", ICLR 2023, <https://arxiv.org/abs/2203.11171>, abstract: the method "samples a diverse set of reasoning paths ... and then selects the most consistent answer". On FinQA specifically, Chen et al. (2023), Table 2, report 64.5 → 68.1 for Program-of-Thoughts with self-consistency.

**Change.** Generate k = 5 programs (temperature about 0.7), execute each, and group by executed value with the tolerance of `answers_match`. Return the majority value if its vote share is at least τ; otherwise return the refusal phrase. Choose τ on the FinQA **dev** split (883 examples, never on test) to meet a target selective risk, and plot the risk–coverage curve.

[HYPOTHESIS] Vote share separates right from wrong answers well enough to be useful for this model. Check: AUROC of vote share against correctness on dev; proceed only if it is clearly above 0.5 with a CI that excludes it.

**Cost.** k times the generation cost. Offer it as a config switch.

## 4. P2 — training-data changes

### P2-1. Redesign the SFT target so that every token can be derived from the prompt

**Problem.** [CODE] The target built in [scripts/02_run_sft.py:32-38](scripts/02_run_sft.py#L32-L38) and [src/data_formatting.py:59-64](src/data_formatting.py#L59-L64) is

```
<thought>
Supporting Facts: {'table_1': 'the 2014 net revenue of amount ( in millions ) is $ 5735 ;', 'text_12': '...'}
Reasoning Steps: subtract(5829, 5735)
</thought>
<answer>
94.0
</answer>
```

and the prompt built in [src/data_formatting.py:19-43](src/data_formatting.py#L19-L43) joins sentences with spaces and prints table rows without numbering. Three parts of the target cannot be derived from that prompt:
1. the keys `table_1`, `text_12`: no index is visible in the input;
2. the table "facts": templated sentences that do not occur verbatim in the linearised table;
3. the numeric answer (P1-1).

[MEASURED] The model's cited keys equal the gold set in 23 of 100 SFT responses, and in 11 of the 53 wrong answers. The model is being trained to emit plausible identifiers it cannot know. [SOURCE] Ji et al. (2023), "Survey of Hallucination in Natural Language Generation", ACM Computing Surveys 55(12), <https://doi.org/10.1145/3571730> (arXiv <https://arxiv.org/abs/2202.03629>), §3.1 "Hallucination from Data", "The main cause of hallucination from data is source-reference divergence", that is, references containing content the source does not support.

**Change.**
1. Prompt: number every text sentence and table row with the FinQA index, for example `[text_12] ...` and `[table_3] total facilities | 32.8 | 23.2 | 56.0`. Keep the header row visible.
2. Target, in this order:
   ```
   <thought>
   Evidence: table_1, table_8
   Reasoning Steps: subtract(5829, 5735)
   </thought>
   ```
   Evidence is now a list of visible identifiers, so it can be scored (P0-3) and constrained to identifiers present in the prompt (same mechanism as P1-4).
3. Drop the numeric `<answer>` from the target. The executor supplies it (P1-1). If a self-contained answer is wanted for the demo, append the executor's result after generation.
4. Use the same prompt builder everywhere (`02`, `05`, RLAIF, DSPy). `02_run_sft.py` currently has its own copy (`format_finqa_github_to_chat`).

**Accept when** evidence precision and recall are reported, and program accuracy on dev is not lower than with the old format (paired test).

### P2-2. Teach refusal in SFT, in the same output format as answers

**Problem.** [CODE] SFT data contains no unanswerable example (`02_run_sft.py:117-120` formats the raw train split only). Refusal is introduced only at the DPO stage, and there the `chosen` side is the bare sentence with no tags ([scripts/generate_data_RLAIF.py:290-294](scripts/generate_data_RLAIF.py#L290-L294)), while every answer the model has ever been trained on starts with `<thought>`. DPO must therefore pull probability toward a response shape the reference policy has never produced. [SOURCE] Zhang et al., "R-Tuning: Instructing Large Language Models to Say 'I Don't Know'", NAACL 2024, <https://arxiv.org/abs/2311.09677>, abstract: "previous instruction tuning methods force the model to complete a sentence no matter whether the model knows the knowledge or not"; the method builds "refusal-aware data" and tunes on it, and it "improves a model's ability to answer known questions and refrain from answering unknown questions". R-Tuning addresses parametric knowledge; the transferable part is the mechanism of putting refusals into the supervised data. [HYPOTHESIS] It transfers to context-grounded refusal; the check is the acceptance criterion below.

**Change.**
1. Add 10–20% unanswerable examples (from the repaired generator, P0-4, all types) to the SFT set with the target
   ```
   <thought>
   Evidence: none
   Reasoning Steps: none
   </thought>
   <answer>
   I cannot answer this based on the provided text.
   </answer>
   ```
2. Use this exact string as the DPO `chosen` for refusal pairs, and update `is_refusal` consumers accordingly (the phrase check still matches).
3. Build training unanswerables from the train split only and evaluation ones from the test split only. [SOURCE] Chen et al. (2021), §4.4: "The three sets do not have overlapping input reports", so this keeps filings disjoint without extra work. Add an assertion on the filing id anyway.

**Accept when** on the full evaluation, refusal recall rises and `false_refusal_rate` on answerable questions stays under a threshold fixed in advance (suggest 3%). Report both; one without the other is not a result.

### P2-3. Label DPO preferences with ground truth, not with a 7B judge

**Problem.** [CODE] `generate_data_RLAIF.py` samples two candidates on FinQA *train* questions and asks Zephyr-7B-β which is better (lines 299–326). For those questions the repository already holds `exe_ans`, the gold program and the gold evidence, and `src/metrics.py` already scores all three deterministically. The README's own rule (primary-metric section) is to prefer exact evaluation when ground truth exists. A judge adds label noise where none is needed. Note also that the Zephyr paper's recipe starts "from a dataset of outputs ranked by a teacher model" (Tunstall et al. 2023, abstract, <https://arxiv.org/abs/2310.16944>); the docstring's attribution of a pairwise 7B-annotator protocol to that paper should be corrected.

Further facts about the current DPO stage [CODE]:
- no validation split and no early stopping (`03_run_dpo.py:191-218` passes only `train_dataset`);
- the logged 97.7% reward accuracy is a training-set figure on pairs with runaway tails. [MEASURED] Text after `</answer>` is present in 1,646 of 1,647 `chosen` and 1,646 of 1,647 `rejected` responses, and `chosen` is the longer side in 1,089 pairs (66%). [HYPOTHESIS] The model separated the pairs on features unrelated to answer quality; the held-out split below is the check;
- every pair is one sample at temperature 0.3 and one at 0.9 (lines 265–266), and the file does not record which is which. [HYPOTHESIS] The label correlates with temperature; record the temperature per candidate to check.

**Change.** Build pairs by rule and record a `pair_type` on each:

| `pair_type` | chosen | rejected | Purpose |
|---|---|---|---|
| `correct_vs_wrong` | sampled candidate whose executed program matches `exe_ans` (else the gold target) | sampled candidate whose executed result is wrong | Fewer confident wrong answers |
| `grounded_vs_ungrounded` | as above | candidate citing a number or evidence id absent from the prompt | Fewer fabricated citations |
| `refuse_vs_fabricate` | formatted refusal (P2-2) | the model's own answer on an unanswerable prompt | Refusal |
| `answer_vs_false_refusal` | correct answer | formatted refusal on an *answerable* prompt | Guards against over-refusal |

Sample k = 4–8 candidates per prompt at one temperature and pair by outcome. Hold out 10% of pairs as `eval_dataset`, log evaluation reward accuracy per `pair_type`, and keep the checkpoint with the best dev `selective_risk`. Keep Zephyr only for pairs the rules cannot order, if any remain.

**Accept when** SFT+DPO beats SFT on dev and test in `selective_risk` and `fabrication_on_unanswerable` with a paired CI that excludes zero, and `false_refusal_rate` stays under the fixed threshold. If the CI spans zero, report that DPO showed no reliable gain.

### P2-4. Check whether the turn-delimiter tokens are trainable under the current LoRA setup

**Background.** [CODE] The project fine-tunes the *base* `meta-llama/Meta-Llama-3-8B` with a hand-written chat template built on `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>`. Both adapter configs have `"modules_to_save": null` and `"trainable_token_indices": null`, so the embedding matrix and `lm_head` are frozen.

**Community report, not an official statement.** [SOURCE] The model card <https://huggingface.co/astronomer/Llama-3-8B-Special-Tokens-Adjusted>, sections "Why We Made This Model" and "Details of the Adjustment", states that in the Llama-3 8B base model "some special tokens for instruction following within its architecture were left untrained", identifies them as rows whose embedding values "are all zeros", sets those rows to the mean of the trained rows in both the input and the output embedding matrix, lists `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>` among them, and warns of "gradient explosions or NaN gradients" in downstream fine-tuning.

[HYPOTHESIS] If this holds for the checkpoint used here, the model cannot learn to emit `<|eot_id|>` through LoRA on attention and MLP layers alone, because its output row stays at zero. That would explain the 100% runaway rate independently of the stop list. **Check first** (one minute on the pod):

```python
m = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B", torch_dtype=torch.bfloat16)
for t in (128006, 128007, 128009):
    print(t, m.get_input_embeddings().weight[t].norm().item(), m.get_output_embeddings().weight[t].norm().item())
```

**Change, only if the norms are zero or near zero.** Pick one:
- initialise those rows to the mean of trained rows (the fix the cited card applies) and train them with PEFT Trainable Tokens. [SOURCE] <https://huggingface.co/docs/peft/package_reference/trainable_tokens>: the method targets "specific token embeddings for fine-tuning without resorting to training the full embedding matrix" and "can also be used in conjunction with LoRA layers". Confirm against the pinned `peft==0.18.1` how the output row is handled, since Llama-3 does not tie input and output embeddings;
- or switch the base to `meta-llama/Meta-Llama-3-8B-Instruct`, whose tokenizer ships the chat template and whose delimiter tokens are trained. This changes the project's "base model" framing, so it is the maintainer's decision.

**Accept when** more than 99% of generations emit `<|eot_id|>` directly after `</answer>` with `skip_special_tokens=False`.

### P2-5. Use one numeric precision for training, evaluation and the shipped model

[CODE] SFT trains in full bf16 (`02_run_sft.py:93-97`), is evaluated in 4-bit NF4 (`05_llm_judge_eval.py:109-115`), DPO trains on the 4-bit SFT-merged model (`03_run_dpo.py:162-176`), and `04_merge_adapters.py:80-91` merges the DPO adapter into float16 weights. The evaluated SFT+DPO model (4-bit base + adapter) is therefore not the shipped merged model, and the SFT number is measured under quantisation it was not trained with.

**Change.** Evaluate each model in the precision it will be served in, and add the merged directory as a fourth entry in `eval_config.yaml` so the shipped artifact has its own row. [HYPOTHESIS] The difference is small; the fourth row is the check.

## 5. P3 — larger steps

### P3-1. Add an evidence-selection stage

[MEASURED] 41 of 100 SFT answers have both a wrong program and a wrong answer, and evidence keys are right in only 23 of 100. [HYPOTHESIS] Evidence selection is the largest remaining error source once arithmetic is delegated. Check: among answers still wrong after execution, compare the share with a wrong evidence set against the share with the right evidence and a wrong program. [SOURCE] Chen et al. (2021): the generator receives "the top 3 ranked facts" (§6, experiment setup), and the retriever reaches "89.66% recall for the top 3 retrieved facts and 93.63% for the top 5" (§6.1). The error analysis (§6.3) attributes 15% of FinQANet's errors to the retriever and splits the rest between missing financial knowledge and numerical reasoning.

**Change.** Two-step generation with the same model: first emit `Evidence:` ids (constrained to visible ids, P2-1), then generate the program conditioned on only those rows and sentences. Train both steps from gold `gold_inds`. Measure evidence recall first; the program step cannot beat it.

### P3-2. Make the DSPy stage match the model it optimises

[CODE] Three mismatches:
- `finqa_metric` awards full credit only if `extract_program` finds a `Reasoning Steps:` line in the `reasoning` field ([src/dspy_program.py:152-154](src/dspy_program.py#L152-L154)), but the `FinancialQA` signature (lines 46–61) never asks for that line or names the DSL. The model is never asked for that line, so full credit (above 0.7) depends on unprompted behaviour.
- The README's option A serves the fine-tuned model, which was trained on the `<thought>/<answer>` format, behind DSPy's own field-marker prompt. The optimiser then tunes instructions for a format the model was never trained on.
- The served model has no `<|eot_id|>` stop (P1-3). Temperature is not an issue here; DSPy already requests 0.0.

**Change.** Add a typed `program` output field described with the DSL, score that field, and execute it for the answer (P1-1). Use DSPy to optimise the prompt of an instruction-following model (for example as a zero-training baseline row in the results table), and evaluate the fine-tuned model in its native format.

## 6. Order of work

1. P0-1, P0-6 (tests, pins), P0-3, P0-4: no GPU needed.
2. P1-1 executor and P1-2, P1-3: re-score the existing responses, then one inference run on the full test split. This gives the first trustworthy baseline table.
3. P2-4 check (one minute). Its outcome decides whether SFT needs token training.
4. P2-1 + P2-2: retrain SFT once with the new prompt, target and refusals.
5. P2-3: rebuild preferences by rule, retrain DPO with a held-out split.
6. P1-4, P1-5: add constrained decoding and agreement-based abstention; tune τ on dev.
7. P0-5 and judge calibration, P2-5 fourth row, then P3.

Rules for every step: tune on FinQA dev (883 examples), report on test once per configuration, compare with paired statistics, and report coverage next to every risk number.

## 7. Checked and found not to need work

[MEASURED] These were suspected and ruled out, so no time should go into them:
- **SFT truncation at 2,048 tokens**: 79 of 6,251 training examples (1.3%) exceed it with the Llama-3 tokenizer. Minor; dropping those examples is enough.
- **Zephyr annotation prompt truncation at 3,072 tokens**: with the Zephyr tokenizer, 9 of the 1,647 stored pairs (0.55%) exceed it once candidates are cut by `truncate_response`, which the current code does. Without that cut it would be 83 (5.0%), so keep the cut. P2-3 removes most Zephyr calls anyway.
- **Leniency of the number-grounding check**: a random integer in [11, 999] is accepted as grounded in about 1.9% of cases, despite the unit rescaling factors. The check is strict enough; its limit is scope (Section 1, item 3), not leniency.

## 8. Implementation status (audit of 2026-12-10)

Audit of the current code against every item above, checked against the artifacts of the first full v2 run (2026-12-09 → 12-10, transformers 5.22.2, TRL 1.19.0; 75 CPU tests pass). "Accepted" means the item's own **Accept when** criterion is met by the run. Interpretation of the results, issues found and next steps are in [RESULTS_REPORT.md](RESULTS_REPORT.md); new proposals there (H1–H9) do not repeat these items.

| Item | Status | Evidence | Gap |
|---|---|---|---|
| P0-1 join on uid | ✅ Implemented, accepted | `src/evaluation.py:41-46` raises `JoinError`; tests `test_join_on_uid_with_shuffled_order`, `test_join_fails_loudly` | — |
| P0-2 full split, paired stats | ✅ Implemented, accepted | `results/test/summary.csv`: 1,147 + 300 per model; `paired.csv` dpo − sft with CI and McNemar | Output file is `results/test/summary.csv`, not `exact_match_summary.csv` |
| P0-3 named rates | ✅ Implemented, accepted | All six rates with bootstrap CIs in `summary.csv` (`src/evaluation.py:93-136`) | Base row's refusal rates are scoring artifacts (RESULTS_REPORT §5.1) |
| P0-4 unanswerable split | ✅ Implemented, accepted | Leak filter `src/data_formatting.py:194-246`; two new generators `:249-299`; test `test_deletion_leak_is_zero_on_test`; per-type recall columns | Evidence-deleted recall only 68% (SFT) |
| P0-5 Prometheus format | ⚠️ Implemented, not accepted | Mistral template + system message `scripts/05b_judge_eval.py:42-56`; no truncation `:131`; `judge_skipped` recorded (2 per model) | 1 parse error (base); judge calibration (`09`/`10`, κ ≥ 0.4) never run |
| P0-6 reproducibility | ✅ Implemented, accepted | Exact pins (`pyproject.toml`, `uv.lock`); FinQA commit + SHA-256 `src/finqa_data.py:22-30`; one chat template `src/data_formatting.py:50`; tests run first and `07` in `run_pipeline.sh`; no auto push | — |
| P1-1 execute the program | ✅ Implemented, accepted | `src/finqa_executor.py`; `test_executor_reproduces_every_gold_program`; 0 arithmetic errors among 266 wrong SFT answers | `tag_answer_exact_match` / `tag_exec_disagreement` empty: v2 targets have no `<answer>` number |
| P1-2 no repetition penalty | ✅ Implemented, accepted | No `repetition_penalty` in any active `generate` call; `test_no_repetition_penalty_and_stop_strings` | The 1.1-vs-1.0 comparison was not run (moot) |
| P1-3 stop tokens | ✅ Implemented, accepted | `generation_config.json` eos [128001, 128009]; test runaway 0.0% for all fine-tuned models | — |
| P1-4 constrained operands | ⚠️ Implemented differently | `backend: "hf"` → grammar checked after decoding, violation = abstention (`Project_Notes.md` choice 3); `grammar_violation_rate` 0.6% | No decode-time constraint; no paired unconstrained run, so acceptance not tested |
| P1-5 abstain on disagreement | ⏸ Implemented, **disabled** | `configs/eval_config.yaml:15-19` `enabled: false`; stage `tune_abstention` skipped | Never run; RESULTS_REPORT §3.5 measures AUROC 0.79 for agreement on train prompts (proposal H1) |
| P2-1 derivable SFT target | ⚠️ Implemented, not accepted | `src/data_formatting.py:97-179`; tests on the v2 prompt/target; evidence P/R 93.3% / 87.5% | No v1-vs-v2 paired comparison on dev |
| P2-2 refusal in SFT | ⚠️ Partially accepted | 1,035 of 6,885 SFT examples (15.0%) are refusals; false refusal 1.3% ≤ 3% | "Refusal recall rises" cannot be shown: no no-refusal baseline on this split |
| P2-3 rule-labelled DPO | ⚠️ Implemented differently, not accepted | `src/preferences.py`; 1,251 + 140 pairs; no Zephyr; checkpoint chosen by held-out reward accuracy (`Project_Notes.md` choices 2, 4) | No measurable gain: dpo − sft +0.1 pt [−0.3, +0.6], fabrication +1.0 pt [0.0, +2.3] |
| P2-4 trainable delimiter tokens | ✅ Implemented, accepted under the revised gate | Input norms ≈ 1.7e-21 → fixed (`special_tokens_fix.json`); `clean_stop_rate` 1.00 on dev | Gate metric changed after a failed gate (documented 2026-12-09); `commit: null` in `special_token_norms.json` |
| P2-5 one precision | ✅ Implemented, accepted | bf16 in all configs and in the `precision` column; merged − adapter −0.2 pt [−0.6, +0.3] | — |
| P3-1 evidence selection | ⏸ Implemented, **disabled** | `two_step_evidence: false` in `sft_config.yaml` and `eval_config.yaml` | Never trained or evaluated |
| P3-2 DSPy alignment | ⏸ Implemented, not run | Typed `program` field `src/dspy_program.py:47-71`, executed at `:156+` | `08` not in the pipeline; usage doc still names the v1 model; vLLM not installed |

**Defects found during the audit** (details and fixes in RESULTS_REPORT §5): substring refusal detection scores the base model's prompt echo as refusals; per-type DPO reward-accuracy metrics lose their pair-type prefix in MLflow (`scripts/03_run_dpo.py:151-160`); `ungrounded_number_rate` counts grammar-violating abstentions; summary `eot_rate` and gate `clean_stop_rate` disagree by construction; the judge's printed mean includes a −1 parse-error score.

## Appendix A — how the [MEASURED] numbers were produced

Inputs: `results/exact_match_scores.csv` (committed) and FinQA `train.json`, `test.json` from <https://github.com/czyssrs/FinQA/tree/main/dataset>. All helper functions named below are in `src/`.

- **Executed-program accuracy (P1-1).** For each SFT / SFT+DPO row: `truncate_response` → `extract_program` → interpreter over `op(arg, arg)` steps supporting `add, subtract, multiply, divide, exp, greater`, `#k` references, `const_k` (with `const_m1 = −1`), operands parsed by `normalize_number`; score with `answers_match(ground_truth, result)`. Programs with table operations count as failures. Interpreter status on SFT: 96 executed, 2 table operations, 2 errors.
- **Error anatomy (Section 1).** From the columns `exact_match` and `program_correct` of the same CSV. Evidence keys: regex `'((?:table|text)_\d+)'` on the text before `Reasoning Steps`, compared as a set with `qa.gold_inds` keys of the test record at `sample_id` (valid for this old file only, see P0-1).
- **Unanswerable leak (P0-4).** For every example, apply `make_unanswerable`; collect the numeric operands of the gold program that are not `#k` or `const_*`; the example leaks if every operand satisfies `is_grounded(v, context_number_set(format_finqa_context(stripped)))`. A variant with exact matching and no rescaling gives 6.8% (test) and 7.9% (train). Examples with no numeric operand (39 test, 192 train) are counted as non-leaking.
- **Token lengths (Section 7).** `tokenizers.Tokenizer.from_file("models/sft_finqa_llama3_final/tokenizer.json")`, prompt from `format_finqa_to_prompt`, completion from `format_finqa_to_target`, plus the 10 chat-template tokens (11 with BOS). Judge and annotator prompt lengths were counted with the Prometheus and Zephyr tokenizers themselves, truncation disabled.
- **Answer decimals (P1-1).** `str(qa.exe_ans)` over train, matched against `-?\d+\.\d+`.

## References

The location of each claim is given where it is used. Each entry was opened and checked; see `IMPROVEMENT_PLAN.factcheck.md`.

- Chen et al. 2021. FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP. <https://arxiv.org/abs/2109.00122>
- Chen et al. 2023. Program of Thoughts Prompting. TMLR. <https://arxiv.org/abs/2211.12588>
- Wang et al. 2023. Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR. <https://arxiv.org/abs/2203.11171>
- Zhang et al. 2024. R-Tuning: Instructing Large Language Models to Say "I Don't Know". NAACL. <https://arxiv.org/abs/2311.09677>
- Rajpurkar et al. 2018. Know What You Don't Know: Unanswerable Questions for SQuAD. ACL. <https://arxiv.org/abs/1806.03822>
- Ji et al. 2023. Survey of Hallucination in Natural Language Generation. ACM Computing Surveys 55(12). <https://doi.org/10.1145/3571730>
- Tunstall et al. 2023. Zephyr: Direct Distillation of LM Alignment. <https://arxiv.org/abs/2310.16944>
- Dietterich 1998. Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. Neural Computation 10(7). <https://doi.org/10.1162/089976698300017197>
- Miller 2024. Adding Error Bars to Evals. <https://arxiv.org/abs/2411.00640>
- Willard & Louf 2023. Efficient Guided Generation for Large Language Models. <https://arxiv.org/abs/2307.09702>
- Hugging Face Transformers, Utilities for Generation (`RepetitionPenaltyLogitsProcessor`). <https://huggingface.co/docs/transformers/main/en/internal/generation_utils>
- Hugging Face PEFT, Trainable Tokens. <https://huggingface.co/docs/peft/package_reference/trainable_tokens>
- Prometheus 2 model card. <https://huggingface.co/prometheus-eval/prometheus-7b-v2.0>
- vLLM, OpenAI-compatible server. <https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/>
- vLLM, Structured Outputs. <https://docs.vllm.ai/en/stable/features/structured_outputs/>
- Astronomer, Llama-3-8B-Special-Tokens-Adjusted model card (community report). <https://huggingface.co/astronomer/Llama-3-8B-Special-Tokens-Adjusted>
