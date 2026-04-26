# Project Notes — Model Alignment FinQA

---

## Evaluation Run Issues & Fixes

### Issue 1 — No Space Left on Device (Container Disk Full)

**Error:**
```
RuntimeError: Data processing error: File reconstruction error: IO Error: No space left on device (os error 28)
Segmentation fault (core dumped)
```

**Root cause:**  
RunPod containers have a separate 20 GB container disk (`/`) distinct from the network volume (`/workspace`). The HuggingFace model cache defaults to `~/.cache/huggingface/` which lives on the container disk. The Llama-3-8B model weights (~16 GB in safetensors format) cannot fit alongside the OS and Python venv on a 20 GB disk.

**Fix — `scripts/run_eval.sh`:**  
Redirect the HuggingFace cache to the network volume before launching any Python script:
```bash
export HF_HOME=/workspace/.cache/huggingface
export TRANSFORMERS_CACHE=/workspace/.cache/huggingface/hub
```
The network volume (`/workspace`) has effectively unlimited space on RunPod; all model downloads now land there instead of the container disk.

---

### Issue 2 — GatedRepoError 401 Unauthorized (Missing HF Token)

**Error:**
```
huggingface_hub.errors.GatedRepoError: 401 Client Error.
OSError: You are trying to access a gated repo.
```

**Root cause:**  
`meta-llama/Meta-Llama-3-8B` is a gated repository. The HuggingFace Hub library authenticates via the environment variable `HF_TOKEN`, but the project `.env` file stores the token under `HF_API_KEY`. The token was never exported to the shell or passed to the Hub library, so all download requests were rejected.

**Fix 1 — `scripts/run_eval.sh`:**  
Read `HF_API_KEY` from `.env` and re-export it as `HF_TOKEN` (the name HuggingFace Hub expects):
```bash
export HF_TOKEN=$(grep '^HF_API_KEY=' .env | cut -d'=' -f2)
```

**Fix 2 — `scripts/05_llm_judge_eval.py`:**  
Explicitly call `hf_login()` at startup so the token is active before any `from_pretrained` call:
```python
hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
if hf_token:
    from huggingface_hub import login as hf_login
    hf_login(token=hf_token, add_to_git_credential=False)
```

---

### Issue 3 — AttributeError / KeyError: 'shape' during Inference

**Error:**
```
KeyError: 'shape'
AttributeError
  File "05_llm_judge_eval.py", line 101, in generate_response
  File "transformers/tokenization_utils_base.py", line 288, in __getattr__
```

**Root cause:**  
In newer versions of `transformers` (≥4.43), `tokenizer.apply_chat_template(..., return_tensors="pt")` returns a `BatchEncoding` object instead of a plain `torch.Tensor`. Passing it directly to `model.generate()` causes an `AttributeError` when the model tries to access `.shape` — `BatchEncoding.__getattr__` looks up keys in its internal dict and raises when `'shape'` isn't found.

**Fix — `scripts/05_llm_judge_eval.py`:**  
Unwrap the result safely before use:
```python
result = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt")
# Newer transformers returns BatchEncoding; older returns a plain tensor
input_ids = (result.input_ids if hasattr(result, "input_ids") else result).to(model.device)
```

---

### Issue 4 — Missing Attention Mask Warning

**Warning:**
```
[transformers] The attention mask is not set and cannot be inferred from input because
pad token is same as eos token. As a consequence, you may observe unexpected behavior.
Please pass your input's `attention_mask` to obtain reliable results.
```

**Root cause:**  
Llama-3 uses the same token for both padding and EOS. When `attention_mask` is not passed to `model.generate()`, transformers cannot infer it automatically and falls back to attending over all tokens including any padding — potentially degrading generation quality.

**Fix — `scripts/05_llm_judge_eval.py`:**  
Explicitly build and pass a full attention mask (all ones, since there is no padding in a single-sample prompt):
```python
attention_mask = torch.ones_like(input_ids)

output_ids = model.generate(
    input_ids,
    attention_mask=attention_mask,
    ...
)
```

---

### Issue 5 — Model Running on CPU Instead of GPU (PyTorch CUDA Version Mismatch)

**Symptom:**  
Inference extremely slow — 1/100 samples not completing after many minutes. `nvidia-smi` showed 0% GPU utilization. bitsandbytes was using `backends/cpu/ops.py` during inference.

**Root cause:**  
The PyTorch installed in the venv (`torch.version.cuda = 13.0`) was compiled for a CUDA version newer than the system driver supports (CUDA 12.4 / driver 550.127.05). `torch.cuda.is_available()` returned `False`, so `device_map="auto"` silently fell back to CPU.

**Diagnosis:**
```bash
nvidia-smi   # check driver / CUDA version
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

**Fix — reinstall PyTorch matching the system CUDA driver (use uv for speed):**
```bash
/workspace/Model_alignment_FinQA/.venv/bin/python -m ensurepip
uv pip install torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu124 \
    --force-reinstall
uv pip install "typing_extensions>=4.13.0" --upgrade  # fix Sentinel import error from downgrade
```
After reinstall: `CUDA available: True`, `GPU: NVIDIA GeForce RTX 4090`.

**Note for future RunPod pods:** always verify `torch.cuda.is_available()` before launching long jobs. Match the `cuXXX` wheel to the CUDA version shown in `nvidia-smi`.

---
