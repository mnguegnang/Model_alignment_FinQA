from dotenv import load_dotenv
from huggingface_hub import HfApi
import os

load_dotenv()

token = os.environ.get("HF_TOKEN") or os.environ.get("HF_API_KEY")
if not token:
    raise EnvironmentError("No HF token found — set HF_TOKEN or HF_API_KEY in .env")

api = HfApi(token=token)
repo_id = "G-Maxime-N/llama3-8b-finqa-dpo"

print(f"Creating repo '{repo_id}' (no-op if exists)...")
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

print("Uploading adapter folder...")
api.upload_folder(
    folder_path="models/dpo_finqa_llama3_aligned_final",
    repo_id=repo_id,
    token=token,
    commit_message="Upload DPO LoRA adapter — llama3-8b-finqa-aligned",
)

print(f"Done — https://huggingface.co/{repo_id}")
