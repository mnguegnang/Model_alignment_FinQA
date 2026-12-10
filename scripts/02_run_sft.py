"""
Stage 2 — SFT of Llama-3-8B (bf16 + LoRA) on FinQA train in the v2 format.

What changed against the July version (IMPROVEMENT_PLAN):
  P2-1  indexed prompt; target = evidence ids + program, no numeric answer
  P2-2  10-20% unanswerable examples (three types, train split only) with the
        formatted refusal target; filings asserted disjoint from test
  P2-4  special-token rows fixed and trained only if the base has them at zero
  P3-1  optional evidence-selection step examples (two_step_evidence)
  P0-6  prompt builder and chat template come from src/, data from the pinned cache

Resumable: checkpoints every `save_steps`; a restart resumes from the newest
complete checkpoint (optimizer, scheduler, RNG and data position restored by
the HF Trainer). The final adapter is written to a tmp dir and moved into
place, then marked complete; a completed stage exits immediately.

MLflow: one run "sft"; the HF MLflowCallback logs losses into it; params,
dataset digests, the drop count and the final adapter are logged as well.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src import tracking  # noqa: E402
from src.data_formatting import (  # noqa: E402
    build_unanswerable_set,
    format_evidence_step_prompt,
    format_evidence_step_target,
    format_finqa_to_prompt,
    format_finqa_to_target,
    format_program_step_prompt,
    gold_evidence_ids,
    refusal_target,
)
from src.finqa_data import filing_of, load_split, report_of  # noqa: E402
from src.generation import EOT_TOKEN  # noqa: E402
from src.resume import (  # noqa: E402
    StageState,
    atomic_dir_commit,
    dir_complete,
    last_checkpoint,
    mark_dir_complete,
    read_json_if_exists,
)
from src.runtime import chdir_root, load_config, set_seed  # noqa: E402


def build_examples(records: list[dict], cfg: dict, seed: int) -> list[dict]:
    """[{'prompt': user_msg, 'completion': target, 'kind': ...}] — chat template applied later."""
    version = cfg["prompt_version"]
    out = [
        {"prompt": format_finqa_to_prompt(r, version), "completion": format_finqa_to_target(r, version), "kind": "answer"}
        for r in records
    ]
    frac = float(cfg.get("refusal_fraction", 0.0))
    if frac > 0:
        n_un = round(frac * len(records) / (1 - frac))
        n_un -= n_un % 3  # balanced over the three types
        for r in build_unanswerable_set(records, n_un, seed=seed):
            out.append({"prompt": format_finqa_to_prompt(r, version), "completion": refusal_target(version), "kind": "refusal"})
    if cfg.get("two_step_evidence"):
        for r in records:
            out.append(
                {"prompt": format_evidence_step_prompt(r), "completion": format_evidence_step_target(r), "kind": "evidence_step"}
            )
            out.append(
                {
                    "prompt": format_program_step_prompt(r, gold_evidence_ids(r)),
                    "completion": format_finqa_to_target(r, version),
                    "kind": "program_step",
                }
            )
    random.Random(seed).shuffle(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sft_config.yaml")
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke runs only")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    final_dir = Path(cfg["final_output_dir"])
    state = StageState("sft")
    if dir_complete(final_dir):
        print(f"SFT already complete: {final_dir}")
        state.mark_done(final_dir=str(final_dir))
        return

    import pandas as pd
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from trl import SFTConfig, SFTTrainer

    from src.model_utils import fix_untrained_special_tokens, load_tokenizer, resolve_revision, write_fix_marker

    # ── Data ─────────────────────────────────────────────────────────────────
    train_all = load_split("train")
    test_reports = {report_of(r) for r in load_split("test")}
    overlap = {report_of(r) for r in train_all} & test_reports
    if overlap:  # Chen et al. 2021 §4.4: splits share no report — assert it (P2-2 item 3)
        raise RuntimeError(f"{len(overlap)} train reports also occur in test, e.g. {sorted(overlap)[:3]}")
    by_filing: dict[str, list[dict]] = {}
    for r in train_all:
        by_filing.setdefault(filing_of(r), []).append(r)
    filings = sorted(by_filing)
    random.Random(seed).shuffle(filings)
    n_val = max(1, round(len(filings) * float(cfg.get("val_fraction", 0.05))))
    val_recs = [r for f in filings[:n_val] for r in by_filing[f]]  # split by filing: no leakage via shared reports
    train_recs = [r for f in filings[n_val:] for r in by_filing[f]]

    tokenizer = load_tokenizer(cfg["model_name_or_path"], cfg.get("model_revision"))

    def to_chat(rows: list[dict]) -> tuple[list[dict], int]:
        out, dropped = [], 0
        for ex in rows:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": ex["prompt"]}], tokenize=False, add_generation_prompt=True
            )
            completion = ex["completion"] + EOT_TOKEN
            n_tok = len(tokenizer(prompt + completion, add_special_tokens=False)["input_ids"]) + 1
            if n_tok > cfg["max_length"]:
                dropped += 1  # IMPROVEMENT_PLAN §7: drop rather than truncate the target away
                continue
            out.append({"prompt": prompt, "completion": completion, "kind": ex["kind"]})
        return out, dropped

    train_rows, dropped_train = to_chat(build_examples(train_recs, cfg, seed))
    val_rows, dropped_val = to_chat(build_examples(val_recs, cfg, seed + 1))
    print(f"SFT train {len(train_rows)} (dropped {dropped_train} > max_length) | val {len(val_rows)} (dropped {dropped_val})")

    # ── Special tokens (P2-4) ────────────────────────────────────────────────
    mode = cfg.get("special_tokens", "auto")
    norms = read_json_if_exists("results/special_token_norms.json")
    if mode == "auto" and norms is None:
        raise RuntimeError("special_tokens: auto needs results/special_token_norms.json — run scripts/00_check_special_tokens.py")
    do_fix = mode == "on" or (mode == "auto" and bool(norms and norms.get("needs_fix")))

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name_or_path"],
        revision=resolve_revision(cfg["model_name_or_path"], cfg.get("model_revision")),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    fixed_ids: list[int] = fix_untrained_special_tokens(model) if do_fix else []
    lora_kwargs = {}
    if do_fix:
        from src.model_utils import special_token_peft_kwargs

        # input rows via trainable tokens, full lm_head via modules_to_save (TRL fused LM head)
        lora_kwargs.update(special_token_peft_kwargs())
    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=cfg["lora_target_modules"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        **lora_kwargs,
    )

    out_dir = cfg["output_dir"]
    training_args = SFTConfig(
        output_dir=out_dir,
        run_name="sft",
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg["lr_scheduler_type"],
        warmup_steps=float(cfg["warmup_ratio"]),  # transformers v5: a float in [0, 1) is a ratio
        logging_steps=cfg["logging_steps"],
        save_strategy=cfg["save_strategy"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        eval_strategy=cfg["eval_strategy"],
        eval_steps=cfg["eval_steps"],
        prediction_loss_only=True,
        bf16=cfg["bf16"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim=cfg["optim"],
        completion_only_loss=True,
        max_length=cfg["max_length"],
        report_to=tracking.trainer_report_to(),
        seed=seed,
    )
    cols = ["prompt", "completion"]
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list([{k: r[k] for k in cols} for r in train_rows]),
        eval_dataset=Dataset.from_list([{k: r[k] for k in cols} for r in val_rows]),
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    params = {**cfg, "n_train": len(train_rows), "n_val": len(val_rows), "special_token_fix": fixed_ids}
    with tracking.stage_run("sft", params=params, state=state):
        df = pd.DataFrame(train_rows)
        tracking.log_dataset(df[cols], name="sft_train", context="training")
        tracking.log_metrics(
            {
                "dropped_over_max_length": dropped_train + dropped_val,
                "n_refusal_examples": int((df["kind"] == "refusal").sum()),
            }
        )
        ckpt = last_checkpoint(out_dir)
        print(f"Resuming from {ckpt}" if ckpt else "Starting SFT from scratch")
        trainer.train(resume_from_checkpoint=ckpt)

        tmp_dir = final_dir.with_name(final_dir.name + ".tmp")
        trainer.save_model(str(tmp_dir))
        tokenizer.save_pretrained(str(tmp_dir))
        if fixed_ids:
            write_fix_marker(tmp_dir, fixed_ids)
        if not any((tmp_dir / n).exists() for n in ("adapter_model.safetensors", "adapter_model.bin")):
            raise RuntimeError(f"adapter weights missing in {tmp_dir}")
        mark_dir_complete(tmp_dir, stage="sft", global_step=trainer.state.global_step)
        atomic_dir_commit(tmp_dir, final_dir)
        tracking.log_artifact(final_dir / "adapter_config.json", "adapter")
        tracking.log_metrics({"final_global_step": trainer.state.global_step})

    if cfg.get("push_to_hub") and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=cfg["hf_hub_repo"], repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(final_dir), repo_id=cfg["hf_hub_repo"], commit_message="SFT v2 adapter")
    state.mark_done(final_dir=str(final_dir))
    print(f"SFT complete → {final_dir}")


if __name__ == "__main__":
    main()
