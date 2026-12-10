"""
Upload a LoRA adapter folder to the Hugging Face Hub as a model repo.

Default: the v2 SFT adapter (the model to ship, used with agreement abstention).
Default target: the existing repo G-Maxime-N/llama3-8b-finqa-sft. Its current
main is tagged (default 'v1') before the new files replace it, so the April
version stays downloadable with revision="v1". Remote files absent from the new
version (e.g. training_args.bin) are deleted in the same commit. A new repo is
created PRIVATE unless --public is given.

The token comes from src/hf_auth.py (HF_TOKEN env, `hf auth login`, or .env
with mode 600); it is never read from the command line.

The Llama 3 licence (§1.b.i) asks a redistributor to ship a copy of the licence
and to start the model name with "Llama 3". The LICENSE file is copied from the
gated base repo (your token must have access) unless --no-license is given.

    .venv/bin/python scripts/push-model-hf-hub.py --dry-run     # list what would be uploaded
    .venv/bin/python scripts/push-model-hf-hub.py --confirm-public   # update the existing public repo
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

from src.hf_auth import TokenError, resolve_token  # noqa: E402

BASE_REPO = "meta-llama/Meta-Llama-3-8B"
NOTICE = ("Meta Llama 3 is licensed under the Meta Llama 3 Community License, "
          "Copyright © Meta Platforms, Inc. All Rights Reserved.")  # licence §1.b.iii, verbatim
IGNORE = [".complete", "training_args.bin", "checkpoint-*", "*.tmp"]  # pickle of trainer args: not needed to load


def human(n: int) -> str:
    for unit, size in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n} B"


def write_abstention_settings(folder: Path, cfg_path: Path, tuning_path: Path) -> Path | None:
    """The abstention rule is inference-time (no weights): ship its settings next to the adapter."""
    if not tuning_path.exists():
        return None
    import yaml

    sc = yaml.safe_load(cfg_path.read_text())["self_consistency"]
    t = json.loads(tuning_path.read_text())
    out = folder / "abstention.json"
    out.write_text(json.dumps({
        "rule": "sample k programs, execute them, answer the majority value if its vote share >= tau, else abstain",
        "k": sc["k"], "temperature": sc["temperature"], "tau": t["tau"],
        "chosen_on": f"{t['split']} split, coverage floor {t['min_coverage']}",
        "dev_auroc_vote_share": round(t["auroc"], 4),
        "dev_coverage_at_tau": round(t["dev_coverage_at_tau"], 4),
        "dev_selective_risk_at_tau": round(t["dev_selective_risk_at_tau"], 4),
    }, indent=2) + "\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="models/sft_finqa_v2_final")
    ap.add_argument("--repo-id", default="G-Maxime-N/llama3-8b-finqa-sft")
    ap.add_argument("--public", action="store_true", help="a NEW repo is created public (default: private)")
    ap.add_argument("--tag-previous", default="v1",
                    help="tag the repo's current main before overwriting it ('' = no tag)")
    ap.add_argument("--confirm-public", action="store_true",
                    help="required to upload into an existing PUBLIC repo (visible at once)")
    ap.add_argument("--no-license", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not (folder / "adapter_config.json").exists():
        print(f"{folder} has no adapter_config.json", file=sys.stderr)
        return 1
    card = folder / "README.md"
    if not card.exists() or "[More Information Needed]" in card.read_text():
        print(f"{card} is missing or still the empty template: write the model card first", file=sys.stderr)
        return 1

    try:
        _, token = resolve_token()  # None → huggingface_hub finds it (env or login file)
    except TokenError as exc:
        print(exc, file=sys.stderr)
        return 1
    api = HfApi(token=token)

    # Llama 3 licence §1.b.i(A): ship a copy of the licence; §1.b.iii: keep the
    # attribution in a "Notice" text file; §1.b.iv: the Acceptable Use Policy applies.
    if not args.no_license:
        for name in ("LICENSE", "USE_POLICY.md"):
            if (folder / name).exists():
                continue
            if args.dry_run:
                print(f"would copy {name} from {BASE_REPO}")
            else:
                shutil.copy(hf_hub_download(BASE_REPO, name, token=token), folder / name)
        if not args.dry_run:
            (folder / "NOTICE").write_text(NOTICE + "\n")
    if not args.dry_run:
        write_abstention_settings(folder, Path("configs/eval_config.yaml"), Path("results/abstention_tuning.json"))

    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name not in IGNORE)
    local = {p.name for p in files} | {"LICENSE", "USE_POLICY.md", "NOTICE", "abstention.json"}

    exists = api.repo_exists(args.repo_id)
    if exists:
        info = api.model_info(args.repo_id)
        remote = set(api.list_repo_files(args.repo_id))
        stale = sorted(remote - local - {".gitattributes"})
        tags = {t.name for t in api.list_repo_refs(args.repo_id).tags}
        print(f"repo: {args.repo_id} (exists, {'PRIVATE' if info.private else 'PUBLIC'}, main = {info.sha[:8]})")
        if args.tag_previous:
            print(f"  previous version {'already tagged' if args.tag_previous in tags else 'will be tagged'} "
                  f"'{args.tag_previous}'")
        if stale:
            print(f"  remote files not in the new version, to delete: {stale}")
    else:
        info, stale, tags = None, [], set()
        print(f"repo: {args.repo_id} (new, {'public' if args.public else 'private'})")
    for p in files:
        print(f"  {p.name:32s} {human(p.stat().st_size):>10s}")
    if args.dry_run:
        print("(also: LICENSE, USE_POLICY.md, NOTICE and abstention.json, added at upload)")
        return 0
    if exists and not info.private and not args.confirm_public:
        print("This repo is PUBLIC: the upload is visible at once. Re-run with --confirm-public.", file=sys.stderr)
        return 1

    if exists and args.tag_previous and args.tag_previous not in tags:
        api.create_tag(args.repo_id, tag=args.tag_previous, revision=info.sha,
                       tag_message="Previous version, kept before the v2 upload")
    if not exists:
        api.create_repo(args.repo_id, repo_type="model", private=not args.public)
    commit = api.upload_folder(
        folder_path=str(folder),
        repo_id=args.repo_id,
        ignore_patterns=IGNORE,
        delete_patterns=stale or None,
        commit_message="v2: SFT LoRA adapter with abstention settings (FinQA)",
    )
    print(f"Done: {commit.commit_url}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
