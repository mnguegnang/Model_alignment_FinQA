"""
Crash-safe progress for long GPU jobs.

Three mechanisms, used by every stage:

1. JsonlStore — append-only results file keyed by a unique id. Each record is
   flushed and fsync'ed, so after a pod is pre-empted the file holds every
   finished item and at most one torn last line, which `load` drops. A restart
   skips the keys already present.
2. StageState — state/<stage>.json holding the MLflow run id and a `done`
   flag. run_pipeline.sh skips a done stage; a restarted stage resumes the same
   MLflow run.
3. last_checkpoint — the newest Trainer checkpoint-N directory, passed to
   `trainer.train(resume_from_checkpoint=...)`. Passing True when no
   checkpoint exists raises in transformers (trainer.py v5.27.0), so the path
   or None is passed instead.

All writes of whole files go through `atomic_write_*` (write tmp → fsync →
os.replace), so a reader never sees a half-written file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATE_DIR = Path(os.environ.get("PIPELINE_STATE_DIR", PROJECT_ROOT / "state"))


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


class JsonlStore:
    """Append-only JSONL keyed by `key_field`."""

    def __init__(self, path: str | Path, key_field: str = "key"):
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[str] = set()
        self._dropped = 0
        for rec in self._read():
            self._keys.add(str(rec[self.key_field]))

    def _read(self) -> Iterator[dict]:
        if not self.path.exists():
            return
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self._dropped += 1  # torn final line after a kill
                    continue
                if self.key_field in rec:
                    yield rec

    def __contains__(self, key: object) -> bool:
        return str(key) in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    @property
    def dropped_lines(self) -> int:
        return self._dropped

    def append(self, record: dict) -> None:
        key = str(record[self.key_field])
        if key in self._keys:
            return
        with open(self.path, "a") as f:
            f.write(json.dumps(record, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._keys.add(key)

    def records(self) -> list[dict]:
        """All records, last write wins per key."""
        out: dict[str, dict] = {}
        for rec in self._read():
            out[str(rec[self.key_field])] = rec
        return list(out.values())

    def compact(self) -> None:
        """Rewrite without torn lines or duplicates (atomic)."""
        atomic_write_text(self.path, "".join(json.dumps(r, default=str) + "\n" for r in self.records()))


def pending(items: Iterable[dict], store: JsonlStore, key_field: str = "key") -> list[dict]:
    return [it for it in items if str(it[key_field]) not in store]


class StageState:
    def __init__(self, stage: str, state_dir: Path | None = None):
        self.stage = stage
        self.path = (state_dir or STATE_DIR) / f"{stage}.json"
        self.data: dict[str, Any] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    @property
    def done(self) -> bool:
        return bool(self.data.get("done"))

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def update(self, **kw: Any) -> None:
        self.data.update(kw)
        atomic_write_json(self.path, self.data)

    def mark_done(self, **kw: Any) -> None:
        self.update(done=True, **kw)

    def reset(self) -> None:
        self.data = {}
        if self.path.exists():
            self.path.unlink()


_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


def last_checkpoint(output_dir: str | Path) -> str | None:
    """Newest complete checkpoint-N under output_dir, or None.

    A checkpoint counts as complete only if trainer_state.json exists: the
    Trainer writes it last, so a directory cut short by pre-emption is skipped.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for child in root.iterdir():
        m = _CKPT_RE.match(child.name)
        if m and child.is_dir() and (child / "trainer_state.json").exists():
            step = int(m.group(1))
            if best is None or step > best[0]:
                best = (step, child)
    return str(best[1]) if best else None


def atomic_dir_commit(tmp_dir: str | Path, final_dir: str | Path) -> None:
    """Move a fully written tmp directory into place (replaces final_dir)."""
    tmp_dir, final_dir = Path(tmp_dir), Path(final_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)


def dir_complete(path: str | Path) -> bool:
    return (Path(path) / ".complete").exists()


def mark_dir_complete(path: str | Path, **info: Any) -> None:
    atomic_write_json(Path(path) / ".complete", info)


def read_json_if_exists(path: str | Path) -> Any:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None
