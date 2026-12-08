---
name: reference-nebius-docs
description: How to read Nebius AI Cloud docs and prices verbatim (raw .md pages, llms.txt index, nebius.com/prices) for cloud-cost questions
metadata:
  type: reference
---

- Index: https://docs.nebius.com/llms.txt. Any docs page is raw Markdown at `<url>.md`, so curl it and grep instead of a summarising fetch.
- Compute prices: https://docs.nebius.com/compute/resources/pricing.md. L40S is billed GPU + vCPU + RAM separately; other GPUs list a GPU-hour price only.
- Marketing prices + FAQ: https://nebius.com/prices (L40S preemptible is a flat rate; public IP and traffic are free).
- Findings for this repo are in docs/NEBIUS_GUIDE.md (read 2026-12-08). Related: [[runpod-guide]].
