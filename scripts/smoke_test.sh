#!/usr/bin/env bash
# Run on your laptop BEFORE renting a GPU (CPU only, a few minutes), after the
# environment exists (see README "Environment"):
#   bash scripts/smoke_test.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=.venv/bin/python
[ -x "$PY" ] || { echo "No .venv — create it first (README: Environment)"; exit 1; }
export MLFLOW_DISABLE=0
MLFLOW_TRACKING_URI="sqlite:///$(mktemp -d)/smoke.db"
export MLFLOW_TRACKING_URI
"$PY" -m pytest -q -m "not gpu"   # unit tests + tiny-model resume smoke test + MLflow run-resume test
"$PY" -c "import torch, transformers, trl, peft, mlflow; print('torch', torch.__version__, '| transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| mlflow', mlflow.__version__)"
for f in scripts/0*.py scripts/1*.py scripts/gate_check.py; do "$PY" -m py_compile "$f"; done
echo "Smoke test passed."
