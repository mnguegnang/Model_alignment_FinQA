"""
Stage 5b — Prometheus 2 judge (secondary metric) on a seeded answerable subset.

P0-5 fixes:
  - the prompt is wrapped in the judge tokenizer's chat template (Mistral
    instruct format) with the model card's system message prepended, as the
    card's "Prompt Format › Absolute Grading" section shows;
  - prompts are counted with the judge's own tokenizer and NEVER truncated:
    one longer than judge_max_tokens is recorded as judge_skipped;
  - greedy decoding (temperature 0), judge ≠ generator.

The judge sees the response WITH its executed answer appended, and a reference
built from the gold evidence + program + exe_ans. Its numbers are evidence only
after scripts/09 + 10 measure agreement with human labels (kappa ≥ 0.4).

Resumable: results/judge/<model>.jsonl, one line per (uid, rubric).
Writes results/eval_scores.csv in the (model_key, sample_id) layout that 09/10 read.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.data_formatting import format_finqa_to_target  # noqa: E402
from src.metrics import (  # noqa: E402
    FAITHFULNESS_RUBRIC,
    REASONING_RUBRIC,
    build_prometheus_prompt,
    parse_prometheus_response,
    score_response,
)
from src.resume import JsonlStore, StageState  # noqa: E402
from src.runtime import EVAL_SETS_DIR, chdir_root, load_config, read_jsonl  # noqa: E402

# Prometheus 2 model card, "Prompt Format › Absolute Grading".
PROMETHEUS_SYSTEM = (
    "You are a fair judge assistant tasked with providing clear, objective feedback based on specific criteria, "
    "ensuring each assessment reflects the absolute standards set for performance."
)
RUBRICS = {"faithfulness": FAITHFULNESS_RUBRIC, "reasoning_accuracy": REASONING_RUBRIC}


def wrap_for_judge(tokenizer, user_content: str) -> str:
    """Mistral-instruct wrapping. Mistral templates accept no system role, so
    the system message is prepended to the user turn, which is what FastChat's
    'mistral' conversation template produces ('[INST] {system}\\n{user} [/INST]')."""
    content = f"{PROMETHEUS_SYSTEM}\n{user_content}"
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return f"[INST] {content} [/INST]"


def with_executed(item: dict, row: dict) -> str:
    s = score_response(
        row["response"],
        row["user_prompt"],
        item["question_type"],
        item["ground_truth"],
        item["gold_program"],
        item["gold_evidence"],
        item["record"]["table"],
    )
    ans = s["executed_answer"]
    return s["response_truncated"] + (f"\nExecuted answer: {ans}" if ans is not None else "\nExecuted answer: none")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    from src.model_utils import resolve_revision

    # Pinned on first use and reused on restart (state/revisions.json): an unpinned
    # judge could change between runs, and its scores would not be comparable.
    judge_rev = resolve_revision(cfg["prometheus_model_id"], cfg.get("prometheus_revision"))
    items = {it["uid"]: it for it in read_jsonl(EVAL_SETS_DIR / f"{args.split}_items.jsonl")}
    answerable = sorted(u for u, it in items.items() if it["question_type"] == "answerable")
    subset = sorted(random.Random(cfg.get("sample_seed", 42)).sample(answerable, min(cfg["judge_subset_size"], len(answerable))))
    res_dir = Path(cfg["results_dir"])

    import pandas as pd
    import torch

    from src.model_utils import free, load_causal_lm

    state = StageState(f"judge_{args.split}")
    rows_out: list[dict] = []
    with tracking.stage_run(
        f"judge_{args.split}",
        params={
            "judge": cfg["prometheus_model_id"],
            "judge_revision": judge_rev,
            "subset": len(subset),
            "max_tokens": cfg["judge_max_tokens"],
        },
        state=state,
    ):
        judge = tok = None
        for key in cfg["models"]:
            resp_path = res_dir / "responses" / args.split / f"{key}.jsonl"
            if not resp_path.exists():
                continue
            responses = {r["uid"]: r for r in read_jsonl(resp_path)}
            store = JsonlStore(res_dir / "judge" / args.split / f"{key}.jsonl", key_field="key")
            for uid in subset:
                if uid not in responses:
                    continue
                item, row = items[uid], responses[uid]
                for rname, rubric in RUBRICS.items():
                    k = f"{uid}|{rname}"
                    if k in store:
                        continue
                    if judge is None:
                        from transformers import AutoTokenizer

                        tok = AutoTokenizer.from_pretrained(cfg["prometheus_model_id"], revision=judge_rev)
                        judge = load_causal_lm(cfg["prometheus_model_id"], precision="bf16", revision=judge_rev)
                    reference = format_finqa_to_target(item["record"], "v2") + f"\nExecuted answer: {item['ground_truth']}"
                    prompt = wrap_for_judge(
                        tok, build_prometheus_prompt(row["user_prompt"], with_executed(item, row), reference, rubric)
                    )
                    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
                    if ids.shape[1] > cfg["judge_max_tokens"]:
                        store.append(
                            {
                                "key": k,
                                "uid": uid,
                                "rubric": rname,
                                "score": None,
                                "judge_skipped": True,
                                "n_tokens": int(ids.shape[1]),
                            }
                        )
                        continue
                    ids = ids.to(judge.device)
                    with torch.no_grad():
                        out = judge.generate(
                            ids,
                            attention_mask=torch.ones_like(ids),
                            max_new_tokens=512,
                            do_sample=False,
                            pad_token_id=tok.eos_token_id,
                        )
                    text = tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True)
                    store.append(
                        {
                            "key": k,
                            "uid": uid,
                            "rubric": rname,
                            "score": parse_prometheus_response(text),
                            "judge_skipped": False,
                            "n_tokens": int(ids.shape[1]),
                            "feedback": text,
                        }
                    )
            for rec in store.records():
                rows_out.append({**rec, "model_key": key})
        if judge is not None:
            free(judge)

        long = pd.DataFrame(rows_out)
        if long.empty:
            print("No responses to judge.")
            return
        wide = long.pivot_table(index=["model_key", "uid"], columns="rubric", values="score", aggfunc="first").reset_index()
        skipped = long.groupby("model_key")["judge_skipped"].sum()
        parse_err = long[(~long["judge_skipped"]) & (long["score"] == -1)].groupby("model_key").size()
        wide = wide.rename(columns={"uid": "sample_id"})
        wide["hallucination"] = wide["faithfulness"].map(
            lambda s: "error" if s is None or s != s or s == -1 else ("yes" if s <= 2 else "no")
        )
        wide.to_csv(res_dir / "eval_scores.csv", index=False)
        for key in wide["model_key"].unique():
            sub = wide[wide["model_key"] == key]
            tracking.log_metrics(
                {
                    f"{key}_faithfulness_mean": float(sub["faithfulness"][sub["faithfulness"] > 0].mean()),
                    f"{key}_reasoning_mean": float(sub["reasoning_accuracy"][sub["reasoning_accuracy"] > 0].mean()),
                    f"{key}_judge_skipped": float(skipped.get(key, 0)),
                    f"{key}_judge_parse_errors": float(parse_err.get(key, 0)),
                }
            )
        # parse errors are scored −1: exclude them, as the MLflow metrics above do (§5 issue 5)
        print(wide.groupby("model_key")[["faithfulness", "reasoning_accuracy"]].agg(lambda c: c[c > 0].mean()))
        print(f"judge_skipped per model: {skipped.to_dict()} | parse errors: {parse_err.to_dict()}")
        tracking.log_artifact(res_dir / "eval_scores.csv")
        tracking.set_tag_safe("judge_validated", "pending_09_10")
    state.mark_done()


if __name__ == "__main__":
    main()
