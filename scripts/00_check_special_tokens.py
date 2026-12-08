"""
Stage 0b (P2-4) — are Llama-3's turn-delimiter embeddings trained in the base?

Prints and saves the input/output embedding norms of <|start_header_id|>
(128006), <|end_header_id|> (128007) and <|eot_id|> (128009) and the resolved
model commit. 02_run_sft.py (special_tokens: auto) reads the result and, only
if a row is near zero, mean-initialises and trains those rows.

About one minute on a GPU; runs on CPU with ~32 GB RAM.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.model_utils import needs_special_token_fix, resolve_revision, special_token_norms  # noqa: E402
from src.resume import StageState, atomic_write_json  # noqa: E402
from src.runtime import chdir_root, load_config  # noqa: E402

OUT = Path("results/special_token_norms.json")


def main() -> None:
    chdir_root()
    cfg = load_config("configs/sft_config.yaml")
    state = StageState("check_special_tokens")
    if state.done and OUT.exists():
        print(f"Already done → {OUT}")
        return
    import torch
    from transformers import AutoModelForCausalLM

    with tracking.stage_run("check_special_tokens", params={"model": cfg["model_name_or_path"]}, state=state):
        model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name_or_path"],
            revision=resolve_revision(cfg["model_name_or_path"], cfg.get("model_revision")),
            dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else "cpu",
        )
        norms = special_token_norms(model)
        result = {
            "model": cfg["model_name_or_path"],
            "commit": getattr(model.config, "_commit_hash", None),
            "norms": {str(k): v for k, v in norms.items()},
            "needs_fix": needs_special_token_fix(norms),
        }
        for t, v in norms.items():
            print(f"token {t}: input_norm={v['input_norm']:.6f} output_norm={v['output_norm']:.6f}")
            tracking.log_metrics({f"tok{t}_input_norm": v["input_norm"], f"tok{t}_output_norm": v["output_norm"]})
        print(f"needs_fix={result['needs_fix']}  commit={result['commit']}")
        atomic_write_json(OUT, result)
        tracking.log_artifact(OUT)
    state.mark_done(needs_fix=result["needs_fix"], commit=result["commit"])


if __name__ == "__main__":
    main()
