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


def card(kind, user):
    text = open("docs/MODEL_CARD.md", encoding="utf-8").read()
    if kind == "direct":
        text = text.replace("# Qwen2.5-0.5B Urdu-English (CPT → SFT)", "# Qwen2.5-0.5B Urdu-English (direct SFT, ablation)")
        text = text.replace("This is the **final model**", "This is the **ablation model** (SFT on the untouched base, no CPT). "
                            "The final model is the CPT → SFT version; this one exists to answer research question 2. It is otherwise the same")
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
        with open(f"{folder}/README.md", "w", encoding="utf-8") as f:
            f.write(card(kind, args.user))
        api.upload_folder(folder_path=folder, repo_id=repo, commit_message="upload model")
        print("uploaded", repo)
    repo = f"{args.user}/qwen2.5-0.5b-urdu-cpt-lora"
    api.create_repo(repo, private=args.private, exist_ok=True)
    for run in ("cpt-50", "cpt-75", "cpt-100"):
        if os.path.isdir(f"models/adapters/{run}"):
            api.upload_folder(folder_path=f"models/adapters/{run}", path_in_repo=run, repo_id=repo,
                              commit_message=f"upload {run} adapter")
    print("uploaded", repo)


if __name__ == "__main__":
    main()
