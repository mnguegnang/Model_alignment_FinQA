"""
Stage 3 — DPO on the SFT-merged model with rule-labelled pairs (P2-3).

Reference policy: the SFT adapter is merged into the base first; a FRESH LoRA
adapter is trained on top with ref_model=None, so TRL's adapter-disabled
reference is exactly the SFT policy (Rafailov et al. 2023; TRL PEFT docs).

  --merge-only   merge the SFT adapter (bf16, P2-5) and exit; idempotent

Held-out selection: 10% of pairs (stratified by pair_type, grouped by prompt)
are the eval_dataset; reward accuracy is logged overall and per pair_type, and
the checkpoint with the best eval reward accuracy is kept
(load_best_model_at_end). Selection by dev selective risk across checkpoints
is available via 05 --split dev.

Resumable: checkpoints every save_steps; restart resumes from the newest one.
MLflow: run "dpo" (HF callback logs rewards/*, logps/*, eval_*).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src import tracking  # noqa: E402
from src.generation import EOT_TOKEN  # noqa: E402
from src.resume import StageState, atomic_dir_commit, dir_complete, last_checkpoint, mark_dir_complete  # noqa: E402
from src.runtime import chdir_root, load_config, read_jsonl, set_seed  # noqa: E402


def per_type_key(key: str, ptype: str) -> str:
    """'eval_rewards/accuracies' or 'eval_<ptype>_loss' → 'eval_<ptype>/rewards/accuracies', 'eval_<ptype>/loss'."""
    for prefix in (f"eval_{ptype}_", f"eval_{ptype}/", "eval_"):
        if key.startswith(prefix):
            return f"eval_{ptype}/{key[len(prefix):]}"
    return f"eval_{ptype}/{key}"


def to_dpo_rows(rows: list[dict], tokenizer) -> list[dict]:
    out = []
    for r in rows:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True
        )
        out.append(
            {
                "prompt": prompt,
                "chosen": r["chosen"] + EOT_TOKEN,  # SFT and generation stop on <|eot_id|>
                "rejected": r["rejected"] + EOT_TOKEN,
                "pair_type": r["pair_type"],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/dpo_config.yaml")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--max-steps", type=int, default=-1, help="smoke runs only")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    set_seed(42)

    from src.model_utils import merge_adapter

    if args.merge_only:
        st = StageState("merge_sft")
        with tracking.stage_run("merge_sft", params={"adapter": cfg["sft_adapter_path"]}, state=st):
            merge_adapter(cfg["base_model_id"], cfg["sft_adapter_path"], cfg["sft_merged_path"], cfg.get("model_revision"))
        st.mark_done()
        return

    final_dir = Path(cfg["final_output_dir"])
    state = StageState("dpo")
    if dir_complete(final_dir):
        print(f"DPO already complete: {final_dir}")
        state.mark_done()
        return
    if not dir_complete(cfg["sft_merged_path"]):
        raise RuntimeError("SFT-merged model missing — run: python scripts/03_run_dpo.py --merge-only")

    import pandas as pd
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer

    from src.model_utils import load_causal_lm, load_tokenizer

    tokenizer = load_tokenizer(cfg["sft_merged_path"])
    train_rows = to_dpo_rows(read_jsonl(Path(cfg["train_path"])), tokenizer)
    eval_rows = to_dpo_rows(read_jsonl(Path(cfg["eval_path"])), tokenizer)
    print(f"DPO pairs: train {len(train_rows)} | eval {len(eval_rows)}")
    if not train_rows or not eval_rows:
        raise RuntimeError("empty preference split — run scripts/01_build_preference_pairs.py")

    model = load_causal_lm(cfg["sft_merged_path"], precision=cfg.get("precision", "bf16"), device_map={"": 0}, for_training=True)
    peft_config = LoraConfig(
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=cfg["lora_target_modules"],
        lora_dropout=cfg["lora_dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    out_dir = cfg["output_dir"]
    training_args = DPOConfig(
        output_dir=out_dir,
        run_name="dpo",
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]),
        num_train_epochs=cfg["num_train_epochs"],
        max_steps=args.max_steps,
        logging_steps=cfg["logging_steps"],
        optim=cfg["optim"],
        bf16=cfg["bf16"],
        beta=cfg["beta"],
        max_length=cfg["max_length"],
        gradient_checkpointing=cfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        save_strategy=cfg["save_strategy"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        eval_strategy=cfg["eval_strategy"],
        eval_steps=cfg["eval_steps"],
        load_best_model_at_end=cfg["load_best_model_at_end"],
        metric_for_best_model=cfg["metric_for_best_model"],
        greater_is_better=cfg["greater_is_better"],
        report_to=tracking.trainer_report_to(),
        seed=42,
    )
    cols = ["prompt", "chosen", "rejected"]
    eval_sets = {"all": Dataset.from_list([{k: r[k] for k in cols} for r in eval_rows])}
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=training_args,
        train_dataset=Dataset.from_list([{k: r[k] for k in cols} for r in train_rows]),
        eval_dataset=eval_sets["all"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    by_type: dict[str, list[dict]] = {}
    for r in eval_rows:
        by_type.setdefault(r["pair_type"], []).append({k: r[k] for k in cols})

    class PerTypeEval(TrainerCallback):
        """Held-out reward accuracy, margins and log-probabilities per pair_type
        at the end of training. TRL names its reward metrics 'eval_rewards/…'
        whatever metric_key_prefix is, so every key is re-prefixed with the pair
        type before logging (RESULTS_REPORT.md §5 issue 2); chosen/rejected
        log-probabilities are kept so a falling chosen likelihood is visible (H7f)."""

        KEEP = ("rewards/", "logps/", "loss")

        def on_train_end(self, args, state, control, **kw):
            for ptype, rows in by_type.items():
                m = trainer.evaluate(Dataset.from_list(rows), metric_key_prefix=f"eval_{ptype}")
                tracking.log_metrics(
                    {per_type_key(k, ptype): v for k, v in m.items() if any(s in k for s in self.KEEP)},
                    step=state.global_step,
                )

    trainer.add_callback(PerTypeEval())

    with tracking.stage_run("dpo", params={**cfg, "n_train": len(train_rows), "n_eval": len(eval_rows)}, state=state):
        tracking.log_dataset(pd.DataFrame(train_rows), name="dpo_train", context="training")
        tracking.log_dataset(pd.DataFrame(eval_rows), name="dpo_eval", context="evaluation")
        ckpt = last_checkpoint(out_dir)
        print(f"Resuming from {ckpt}" if ckpt else "Starting DPO from scratch")
        trainer.train(resume_from_checkpoint=ckpt)

        tmp_dir = final_dir.with_name(final_dir.name + ".tmp")
        trainer.model.save_pretrained(str(tmp_dir))
        tokenizer.save_pretrained(str(tmp_dir))
        if not any((tmp_dir / n).exists() for n in ("adapter_model.safetensors", "adapter_model.bin")):
            raise RuntimeError(f"adapter weights missing in {tmp_dir}")
        info = {"best_checkpoint": trainer.state.best_model_checkpoint, "best_metric": trainer.state.best_metric}
        (tmp_dir / "selection.json").write_text(json.dumps(info, indent=2))
        mark_dir_complete(tmp_dir, stage="dpo", **info)
        atomic_dir_commit(tmp_dir, final_dir)
        tracking.log_artifact(final_dir / "selection.json")

    if cfg.get("push_to_hub") and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=cfg["hf_hub_repo"], repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(final_dir), repo_id=cfg["hf_hub_repo"], commit_message="DPO v2 adapter")
    state.mark_done()
    print(f"DPO complete → {final_dir}")


if __name__ == "__main__":
    main()
