# Stage 4a: perplexity on held-out Urdu and English text, plus ARC-Easy accuracy as an English task check.
#
# Perplexity (PPL) = exp(average negative log-likelihood per token). Lower = the model is less "surprised" by real
# text in that language. All models share Qwen's tokenizer, so their PPL values are directly comparable.
# Urdu text: Assignment 1 val split (never trained on, near-duplicates of training docs removed).
# English text: held-out FineWeb-Edu documents (disjoint from the replay buffer).
# ARC-Easy: grade-school science multiple choice; each option is scored by its length-normalised log-likelihood.
#
# run: python src/eval_ppl.py --model base=Qwen/Qwen2.5-0.5B --model cpt-75=out/cpt-75/merged --out results/ppl.json
import argparse
import json
import math

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_cpt import blocks


@torch.no_grad()
def perplexity(model, data, batch=8):
    nll, n = 0.0, 0
    for i in range(0, len(data), batch):
        x = torch.tensor(data[i:i + batch], device=model.device)
        logits = model(input_ids=x).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum")
        nll += loss.item()
        n += x[:, 1:].numel()
    return math.exp(nll / n), n


@torch.no_grad()
def arc_easy(model, tok, limit=None):
    from datasets import load_dataset
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    if limit:
        ds = ds.select(range(limit))
    correct = 0
    for r in ds:
        ctx = f"Question: {r['question']}\nAnswer:"
        ctx_ids = tok(ctx).input_ids
        seqs = [ctx_ids + tok(" " + c).input_ids for c in r["choices"]["text"]]
        width = max(map(len, seqs))
        x = torch.full((len(seqs), width), tok.pad_token_id or 0, device=model.device)
        for j, s in enumerate(seqs):
            x[j, :len(s)] = torch.tensor(s)
        logp = model(input_ids=x).logits.float().log_softmax(-1)
        scores = []
        for j, (s, text) in enumerate(zip(seqs, r["choices"]["text"])):
            tgt = torch.tensor(s[len(ctx_ids):], device=model.device)
            lp = logp[j, len(ctx_ids) - 1:len(s) - 1].gather(-1, tgt[:, None]).sum().item()
            scores.append(lp / len(text))  # acc_norm: per-character
        correct += r["choices"]["label"][max(range(len(scores)), key=scores.__getitem__)] == r["answerKey"]
    return correct / len(ds), len(ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--data", default="data/cpt")
    ap.add_argument("--blocks", type=int, default=256, help="1024-token blocks per language")
    ap.add_argument("--arc-limit", type=int, default=None)
    ap.add_argument("--out", default="results/ppl.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    results = {}
    tok = None
    for spec in args.model:
        name, path = spec.split("=", 1)
        if tok is None:  # every model uses the same Qwen tokenizer
            tok = AutoTokenizer.from_pretrained(path)
            data = {lang: blocks(tok, f"{args.data}/{lang}_val.jsonl", args.blocks * 1024, 1024)
                    for lang in ("urdu", "english")}
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        r = {}
        for lang, d in data.items():
            r[f"ppl_{lang}"], r[f"tokens_{lang}"] = perplexity(model, d)
        r["arc_easy_acc_norm"], r["arc_easy_n"] = arc_easy(model, tok, args.arc_limit)
        results[name] = r
        print(name, r, flush=True)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
