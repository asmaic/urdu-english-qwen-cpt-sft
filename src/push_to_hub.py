# Uploads the trained models to the Hugging Face Hub (deliverable 2).
# Needs a write token once:  huggingface-cli login   (or: export HF_TOKEN=...)
#
#   <user>/qwen2.5-0.5b-urdu-english-cpt-sft     final model, merged (CPT 75% Urdu -> SFT)   <- the demo uses this
#   <user>/qwen2.5-0.5b-urdu-english-direct-sft  ablation: SFT directly on the base model, merged
#   <user>/qwen2.5-0.5b-urdu-cpt-lora            LoRA adapters of the three CPT runs (50 / 75 / 100% Urdu)
#
# run: python src/push_to_hub.py --user <your-hf-username>
import argparse
import os

from huggingface_hub import HfApi

REPOS = {
    "qwen2.5-0.5b-urdu-english-cpt-sft": ("models/sft-cpt75", "final"),
    "qwen2.5-0.5b-urdu-english-direct-sft": ("models/sft-direct", "direct"),
}


LORA_CARD = """---
language: [ur, en]
license: cc-by-nc-sa-4.0
base_model: Qwen/Qwen2.5-0.5B
library_name: peft
tags: [urdu, continual-pretraining, lora]
---

# LoRA adapters: continual pre-training of Qwen2.5-0.5B on Urdu

The three CPT runs of our CS 417 project (Asma Imran, Fatima tuz Zahra). Each adapter was trained on the same 12 M tokens; only the
Urdu share of the mix changes (the rest is English FineWeb-Edu replay). LoRA rank 64, alpha 128, all linear layers, one pass, lr 2e-4.

| Folder | Urdu / English | Urdu perplexity | English perplexity | ARC-Easy |
|---|---|---:|---:|---:|
| base model (no CPT) | | 13.4 | 14.4 | 58.6% |
| `cpt-50` | 50 / 50 | 6.2 | 14.3 | 62.3% |
| `cpt-75` (used for the final model) | 75 / 25 | 5.8 | 14.4 | 62.5% |
| `cpt-100` | 100 / 0 | 5.5 | 16.0 | 58.4% |

```python
from peft import AutoPeftModelForCausalLM
model = AutoPeftModelForCausalLM.from_pretrained("{repo}", subfolder="cpt-75")
```

These are base (not chat) models. Code and report: https://github.com/asmaic/urdu-english-qwen-cpt-sft
"""


def card(kind, user):
    text = open("docs/MODEL_CARD.md", encoding="utf-8").read()
    if kind == "direct":
        start = text.index("This is the **final model**")
        end = text.index("merged into the weights.") + len("merged into the weights.")
        text = text[:start] + (
            "This is the **ablation model** for research question 2: Qwen2.5-0.5B (base) → supervised fine-tuning on the same 21,420\n"
            "Urdu/English ChatML conversations as the final model, but with **no continual pre-training**. LoRA (rank 64), merged into the weights.\n"
            "The final model is `{user}/qwen2.5-0.5b-urdu-english-cpt-sft`.") + text[end:]
        text = text.replace("# Qwen2.5-0.5B Urdu-English (CPT → SFT)", "# Qwen2.5-0.5B Urdu-English (direct SFT, ablation)")
        text = text.replace('name = "{user}/qwen2.5-0.5b-urdu-english-cpt-sft"', 'name = "{user}/qwen2.5-0.5b-urdu-english-direct-sft"')
    return text.replace("{user}", user)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()
    api = HfApi()
    for name, (folder, kind) in REPOS.items():
        repo = f"{args.user}/{name}"
        api.create_repo(repo, private=args.private, exist_ok=True)
        if api.file_exists(repo, "model.safetensors"):  # finished on an earlier run: safe to re-run after a dropped connection
            print("already uploaded", repo)
            continue
        with open(f"{folder}/README.md", "w", encoding="utf-8") as f:
            f.write(card(kind, args.user))
        api.upload_folder(folder_path=folder, repo_id=repo, commit_message="upload model")
        print("uploaded", repo)
    repo = f"{args.user}/qwen2.5-0.5b-urdu-cpt-lora"
    api.create_repo(repo, private=args.private, exist_ok=True)
    api.upload_file(path_or_fileobj=LORA_CARD.replace("{repo}", repo).encode(), path_in_repo="README.md", repo_id=repo, commit_message="model card")
    for run in ("cpt-50", "cpt-75", "cpt-100"):
        if os.path.isdir(f"models/adapters/{run}") and not api.file_exists(repo, f"{run}/adapter_model.safetensors"):
            api.upload_folder(folder_path=f"models/adapters/{run}", path_in_repo=run, repo_id=repo,
                              commit_message=f"upload {run} adapter")
    print("uploaded", repo)


if __name__ == "__main__":
    main()
