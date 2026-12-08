"""
Stage 4 — merge the DPO adapter into the SFT-merged model → the shipped model.

bf16 throughout (P2-5); generation_config stops on <|eot_id|> and decodes
greedily (P1-3). Idempotent: a complete merged directory is left untouched.
The merged model is registered in the MLflow model registry as a logged
artifact pointer (weights stay on the volume; 16 GB is not copied).
Pushing the adapter to the HF Hub is opt-in (--push) and needs HF_TOKEN.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tracking  # noqa: E402
from src.resume import StageState  # noqa: E402
from src.runtime import chdir_root, load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    chdir_root()
    cfg = load_config(args.config)
    dpo = cfg["models"]["dpo"]
    out = cfg["merged_model_path"]

    from src.model_utils import merge_adapter

    state = StageState("merge_dpo")
    with tracking.stage_run("merge_dpo", params={"base": dpo["model_id"], "adapter": dpo["adapter_path"]}, state=state):
        merge_adapter(dpo["model_id"], dpo["adapter_path"], out)
        for name in ("config.json", "generation_config.json", ".complete"):
            tracking.log_artifact(Path(out) / name, "merged_model_pointer")
    state.mark_done(merged=out)

    if args.push:
        if not os.environ.get("HF_TOKEN"):
            raise EnvironmentError("--push needs HF_TOKEN in the environment (RunPod secret)")
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=cfg["hf_adapter_repo"], repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=dpo["adapter_path"], repo_id=cfg["hf_adapter_repo"], commit_message="DPO v2 adapter")
        print(f"Adapter pushed: https://huggingface.co/{cfg['hf_adapter_repo']}")


if __name__ == "__main__":
    main()
