---
name: project-runpod-mlflow-facts
description: Verified platform facts that shaped this repo (RunPod has no spot pods; MLflow file store refused since 3.13; dep-guard trips on doc text)
metadata:
  type: project
---

Facts verified 2026-12-08 that the code and docs/RUNPOD_GUIDE.md depend on:
- RunPod sells on-demand pods only; no spot or preemptible tier (runpod.io/pricing FAQ). Network volumes work on Secure Cloud only and have a fixed size.
- MLflow >= 3.13 raises on the file store unless MLFLOW_ALLOW_FILE_STORE=true, so tracking is sqlite:///<repo>/mlflow.db.
- Llama-3-8B lm_head is untied: PEFT trainable_token_indices must use the dict form to train output rows.
- TRL 1.19 SFTTrainer always uses a fused LM head that reads lm_head.weight/.bias directly: PEFT trainable tokens on lm_head crash; use modules_to_save=['lm_head'] (found only by running the smoke test in the real .venv).
- personal-guard blocks Bash commands whose text names the HF token variable, even plain script edits: ask the user first, then use Edit.
- The dep-guard hook blocks any Bash command whose text contains `uv sync`/`uv run`, even inside a heredoc or doc string; write such files with Write/Edit instead.

**Why:** these reversed earlier assumptions (user asked about spot pricing; guide had a file-store URI).

**How to apply:** re-check prices and versions before reusing; see [[feedback-authoritative-sources]].
