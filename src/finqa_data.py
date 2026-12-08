"""
Pinned, checksummed access to the FinQA splits (IMPROVEMENT_PLAN P0-6).

The repository used to download FinQA from the moving `main` branch in five
places. Every loader now goes through `load_split`, which reads
data/raw/<split>.json, downloads it from a fixed commit when missing, and
refuses a file whose SHA-256 differs from the value recorded below.

Split sizes (Chen et al. 2021, arXiv:2109.00122, §4.4): 6,251 / 883 / 1,147.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

FINQA_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
FINQA_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/{commit}/dataset/{split}.json"

SHA256 = {
    "train": "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
    "dev": "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
    "test": "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
}
SIZES = {"train": 6251, "dev": 883, "test": 1147}


class ChecksumError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_path(split: str, raw_dir: Path | None = None) -> Path:
    return (raw_dir or RAW_DIR) / f"{split}.json"


def download_split(split: str, raw_dir: Path | None = None, timeout: int = 60) -> Path:
    """Download one split from the pinned commit; atomic write; checksum verified."""
    import requests

    if split not in SHA256:
        raise ValueError(f"unknown split {split!r}")
    target = split_path(split, raw_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = FINQA_URL.format(commit=FINQA_COMMIT, split=split)
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    tmp = target.with_suffix(".json.tmp")
    tmp.write_bytes(resp.content)
    digest = _sha256(tmp)
    if digest != SHA256[split]:
        tmp.unlink(missing_ok=True)
        raise ChecksumError(f"{split}: sha256 {digest} != pinned {SHA256[split]}")
    os.replace(tmp, target)
    return target


def load_split(split: str, raw_dir: Path | None = None, verify: bool = True) -> list[dict]:
    """Return the FinQA split as a list of records, downloading it if absent.

    Each record gains `split` and `split_index` keys so that any derived row can
    be joined back to its source by FinQA `id` (P0-1).
    """
    path = split_path(split, raw_dir)
    if not path.exists():
        download_split(split, raw_dir)
    if verify:
        digest = _sha256(path)
        if digest != SHA256[split]:
            raise ChecksumError(
                f"{path} has sha256 {digest}, expected {SHA256[split]} " f"(FinQA@{FINQA_COMMIT[:8]}). Delete it and re-run."
            )
    with open(path) as f:
        data = json.load(f)
    for i, rec in enumerate(data):
        rec["split"] = split
        rec["split_index"] = i
    return data


def index_by_id(records: list[dict]) -> dict[str, dict]:
    """FinQA `id` → record. Raises on duplicate ids (a join on id must be unique)."""
    out: dict[str, dict] = {}
    for rec in records:
        rid = rec["id"]
        if rid in out:
            raise ValueError(f"duplicate FinQA id {rid!r}")
        out[rid] = rec
    return out


def report_of(record: dict) -> str:
    """FinQA source document ('ADI/2009/page_49.pdf'). The released splits are
    disjoint at this level (0 shared filenames across train/dev/test, checked
    on the pinned commit), which is what Chen et al. 2021 §4.4 states."""
    return str(record.get("filename") or str(record.get("id", "")).rsplit("-", 1)[0])


def filing_of(record: dict) -> str:
    """Company + fiscal year ('ADI/2009/page_49.pdf' → 'ADI/2009'). Train and test
    share 243 of 278 test company-years (different pages of the same annual
    report), so this level is used for cross-document donors, not for the
    split-disjointness assertion."""
    filename = str(record.get("filename") or record.get("id", ""))
    parts = filename.split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else filename
