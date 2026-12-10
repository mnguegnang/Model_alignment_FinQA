"""
MLflow integration — one run per pipeline stage, resumable after a crash.

Design (checked against MLflow 3.18.0 and transformers 5.27.0 source):
  - Backend: `sqlite:///<project>/mlflow.db`. Since MLflow 3.13 the plain
    file store raises unless MLFLOW_ALLOW_FILE_STORE=true, and sqlite also
    serves the model registry. Artifacts go to <project>/mlartifacts.
    Override either with MLFLOW_TRACKING_URI / MLFLOW_ARTIFACT_ROOT.
  - Resume: the run id of each stage is kept in state/<stage>.json;
    `mlflow.start_run(run_id=...)` re-opens it and later metrics append.
    MLFLOW_RUN_ID is deliberately NOT used: mlflow deletes it from the
    environment after first use, and the transformers callback raises if it
    is set while a run is active.
  - HF Trainer: the stage run is started here first; MLflowCallback then
    reuses the active run and does not end it. `report_to` defaults to "none"
    in recent transformers, so trainer_report_to() returns ["mlflow"].
  - Params cannot change value inside a run (MlflowException), so
    `log_params` logs each key once and skips keys whose value changed after
    a resume, recording them under a `resumed_param_conflicts` tag instead.
  - Disabled cleanly (every call a no-op) when mlflow is not installed or
    MLFLOW_DISABLE=1 — CPU tests never need a tracking server.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess  # nosec B404
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from src.resume import PROJECT_ROOT, StageState

DEFAULT_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT_NAME", "finqa-alignment")

try:  # pragma: no cover - import guard
    import mlflow

    _HAVE_MLFLOW = True
except ImportError:  # pragma: no cover
    mlflow = None
    _HAVE_MLFLOW = False


def enabled() -> bool:
    return _HAVE_MLFLOW and os.environ.get("MLFLOW_DISABLE", "0") != "1"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")


def artifact_root() -> str:
    return os.environ.get("MLFLOW_ARTIFACT_ROOT", (PROJECT_ROOT / "mlartifacts").as_uri())


def setup(experiment: str = DEFAULT_EXPERIMENT) -> str | None:
    """Point mlflow at the project store and select the experiment."""
    if not enabled():
        return None
    mlflow.set_tracking_uri(tracking_uri())
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(experiment, artifact_location=artifact_root())
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def git_commit() -> str:
    try:
        out = subprocess.run(  # nosec B603 B607
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _flatten(d: dict, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v if isinstance(v, (int, float, bool, str)) or v is None else json.dumps(v, default=str)
    return out


@contextlib.contextmanager
def stage_run(
    stage: str,
    params: dict | None = None,
    tags: dict | None = None,
    log_system_metrics: bool = True,
    state: StageState | None = None,
) -> Iterator[Any]:
    """Open (or re-open) the MLflow run for `stage`. Yields the run or None."""
    if not enabled():
        yield None
        return
    setup()
    st = state or StageState(stage)
    run_id = st.get("mlflow_run_id")
    run = None
    if run_id:
        try:
            run = mlflow.start_run(run_id=run_id, log_system_metrics=log_system_metrics)
        except Exception as exc:  # deleted run or other experiment — start fresh
            print(f"[mlflow] could not resume run {run_id} ({exc}); starting a new run.")
            run = None
    if run is None:
        run = mlflow.start_run(run_name=stage, log_system_metrics=log_system_metrics)
        st.update(mlflow_run_id=run.info.run_id)
    try:
        mlflow.set_tags({"stage": stage, "git_commit": git_commit(), **(tags or {})})
        if params:
            log_params(params)
        yield run
        mlflow.end_run(status="FINISHED")
    except BaseException:
        # KILLED for Ctrl-C / pre-emption signals, FAILED otherwise; the run is
        # re-opened on restart either way.
        mlflow.end_run(status="FAILED")
        raise


def log_params(params: dict) -> None:
    if not enabled() or mlflow.active_run() is None:
        return
    flat = _flatten(params)
    existing = mlflow.get_run(mlflow.active_run().info.run_id).data.params
    new = {k: str(v)[:6000] for k, v in flat.items() if k not in existing}
    conflicts = sorted(k for k, v in flat.items() if k in existing and existing[k] != str(v)[:6000])
    items = list(new.items())
    for i in range(0, len(items), 100):  # MLflow batch limit: 100 params
        mlflow.log_params(dict(items[i : i + 100]))
    if conflicts:
        mlflow.set_tag("resumed_param_conflicts", ",".join(conflicts)[:5000])


_METRIC_NAME_BAD = re.compile(r"[^\w\-. :/]")


def metric_name(key: str) -> str:
    """MLflow allows alphanumerics, _ - . space : / only: 'sft+abstain' → 'sft_plus_abstain'."""
    return _METRIC_NAME_BAD.sub("_", key.replace("+", "_plus_"))


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    if not enabled() or mlflow.active_run() is None:
        return
    clean = {metric_name(k): float(v) for k, v in metrics.items() if v is not None and v == v}
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_artifact(path: str | Path, artifact_path: str | None = None) -> None:
    if enabled() and mlflow.active_run() is not None and Path(path).exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_dict(obj: dict, artifact_file: str) -> None:
    if enabled() and mlflow.active_run() is not None:
        mlflow.log_dict(obj, artifact_file)


def log_dataset(df, name: str, context: str, source: str | None = None) -> None:
    """Record a dataset's digest and schema as a run input (mlflow.data)."""
    if not enabled() or mlflow.active_run() is None:
        return
    ds = mlflow.data.from_pandas(df, source=source, name=name)
    mlflow.log_input(ds, context=context)


def trainer_report_to() -> list[str] | str:
    return ["mlflow"] if enabled() else "none"


def register_model(model_uri: str, name: str) -> None:
    """Register a logged model/artifact URI in the sqlite-backed registry."""
    if enabled():
        mlflow.register_model(model_uri, name)


def set_tag_safe(key: str, value: str) -> None:
    if enabled() and mlflow.active_run() is not None:
        mlflow.set_tag(key, value)


def log_table(df, artifact_file: str) -> None:
    if enabled() and mlflow.active_run() is not None:
        mlflow.log_table(data=df, artifact_file=artifact_file)
