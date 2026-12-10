#!/usr/bin/env bash
# pull_from_pod.sh — run ON YOUR LAPTOP after the pipeline has finished on the pod.
# Copies everything git does not carry (data, adapters, checkpoints, results, logs,
# MLflow DB + artifacts, pipeline state) plus the pod's uncommitted code changes.
#
#   bash scripts/pull_from_pod.sh <POD_IP> <SSH_PORT> [DEST_DIR]
#
#   POD_IP / SSH_PORT: Runpod console → Connect → "SSH over exposed TCP"
#                      (ssh root@<POD_IP> -p <SSH_PORT>). The basic proxy SSH
#                      (ssh.runpod.io) does not support file transfer.
#   DEST_DIR:          default ~/finqa_pod_backup/<date>
#
# Options (environment variables):
#   SSH_KEY=~/.ssh/id_ed25519   private key whose public key is in Runpod settings
#   WITH_MERGED=1               also copy merged full models (~16 GB each; they can be
#                               rebuilt from the adapters with 03 --merge-only / 04)
#   NO_CHECKPOINTS=1            skip intermediate trainer checkpoints (models/*/checkpoint-*)
#   REMOTE_DIR=/Model_alignment_FinQA
#
# Re-running is safe: rsync only transfers what changed and resumes partial files.
# Never copied: .git (on GitHub), .venv, caches, .env (secret), HF model cache.
# Requires rsync on the laptop (macOS: if the built-in rsync fails, `brew install rsync`;
# Windows: run from WSL).
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,13p' "$0"; exit 1
fi
POD_IP="$1"; SSH_PORT="$2"
DEST="${3:-$HOME/finqa_pod_backup/$(date +%Y-%m-%d)}"
REMOTE_DIR="${REMOTE_DIR:-/Model_alignment_FinQA}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
RSH="${RSH:-ssh -p $SSH_PORT -i $SSH_KEY -o ServerAliveInterval=30}"
REMOTE="root@$POD_IP"

command -v rsync >/dev/null || { echo "rsync not found on this machine"; exit 1; }

echo "── Checking the pod"
# shellcheck disable=SC2086
$RSH "$REMOTE" "cd '$REMOTE_DIR' && du -sh models results data logs mlartifacts state 2>/dev/null; \
  if pgrep -f '[r]un_pipeline.sh' >/dev/null; then echo 'WARNING: run_pipeline.sh is still running on the pod'; fi"

excludes=(
  --exclude='/.git/' --exclude='/.venv/' --exclude='__pycache__/' --exclude='/.pytest_cache/'
  --exclude='/.env' --exclude='/models/*.tmp/' --exclude='*.tmp'
)
[ "${WITH_MERGED:-0}" = "1" ] || excludes+=(--exclude='/models/*-merged/')
[ "${NO_CHECKPOINTS:-0}" = "1" ] && excludes+=(--exclude='/models/*/checkpoint-*/')

mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"

echo "── Saving the pod's git state (commit + uncommitted changes) → $DEST/POD_GIT_STATE.txt"
# shellcheck disable=SC2086
$RSH "$REMOTE" "cd '$REMOTE_DIR' && echo \"commit: \$(git rev-parse HEAD)\" && echo && git status --short && echo && git diff" \
  > "$DEST/POD_GIT_STATE.txt"

echo "── Copying $REMOTE:$REMOTE_DIR → $DEST"
rsync -a -h --partial --progress "${excludes[@]}" -e "$RSH" "$REMOTE:$REMOTE_DIR/" "$DEST/"

# MLflow stores absolute artifact paths (file:///Model_alignment_FinQA/mlartifacts/...).
# Point the copied DB at the copied artifacts so `mlflow ui` works on the laptop.
if [ -f "$DEST/mlflow.db" ] && command -v python3 >/dev/null; then
  echo "── Re-pointing MLflow artifact paths to $DEST"
  python3 - "$DEST/mlflow.db" "$REMOTE_DIR" "$DEST" <<'PY'
import sqlite3, sys
db, old, new = sys.argv[1:]
con = sqlite3.connect(db)
n = 0
for (table,) in con.execute("select name from sqlite_master where type='table'").fetchall():
    for col in [r[1] for r in con.execute(f'pragma table_info("{table}")') if "CHAR" in r[2].upper() or "TEXT" in r[2].upper()]:
        n += con.execute(f'update "{table}" set "{col}" = replace("{col}", ?, ?) where "{col}" like ?',
                         (old + "/", new + "/", f"%{old}/%")).rowcount
con.commit()
print(f"   {n} value(s) updated")
PY
fi

echo
echo "Done → $DEST"
echo "  MLflow UI:  cd '$DEST' && mlflow ui --backend-store-uri sqlite:///mlflow.db"
echo "  Code changes not on GitHub, if any: $DEST/POD_GIT_STATE.txt"
