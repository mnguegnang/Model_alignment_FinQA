# Baseline — 2026-12-08 (commit fd3c959, before any edit)

- Test suite: NO SUITE (pytest collected 0; no tests/ dir). Pre-existing fixes count as UNVERIFIED.
- Runtime: conda base py3.11.9 (torch 1.13, transformers 4.48.3, trl 0.9.6, peft 0.3.0; no mlflow, no dspy). Not the pod env.
- black: 16 files would be reformatted
- ruff: 5 errors
- mypy src: 4 errors in 2 files
- bandit: 20 Medium (18x B615 unpinned HF revision, 2x load_dataset), 1 B113 request w/o timeout, 6 Low B311
- pip-audit -r requirements.txt: diskcache 5.6.3 PYSEC-2026-2447 (transitive)
- gitleaks --no-git: 1 hit, .env:5 generic-api-key — .env is gitignored and untracked (not committed)
- FinQA pinned: czyssrs/FinQA@0f16e2867befa6840783e58be38c9efb9229d742
  train 6251 sha256 49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6
  dev 883 sha256 a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51
  test 1147 sha256 831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc
