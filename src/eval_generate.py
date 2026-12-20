# Stage 4b: every model answers the 60 evaluation prompts (greedy decoding, same settings for all models).
# Also records the language-consistency check: is the answer written in the expected language?
#
# run: python src/eval_generate.py --model instruct=Qwen/Qwen2.5-0.5B-Instruct --out results/generations
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from chat_format import CHATML, SYSTEM
from langid import detect

def answer_language(text):
    return detect(text)


def load(path, device):
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    tok.chat_template = CHATML  # identical to Qwen's ChatML when a system message is present
    if tok.pad_token is None:
        tok.pad_token = "<|endoftext|>"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16 if device == "cuda" else torch.float32)
    return tok, model.to(device).eval()


@torch.no_grad()
def generate(model, tok, conversations, max_new_tokens=384, batch=8):
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    outs = []
    for i in range(0, len(conversations), batch):
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                             eos_token_id=stop, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="name=path, repeatable")
    ap.add_argument("--prompts", default="data/eval_prompts.jsonl")
    ap.add_argument("--out", default="results/generations")
    ap.add_argument("--system", default=SYSTEM, help="system prompt (default: ours; the control run gives Qwen-Instruct its own)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    prompts = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    os.makedirs(args.out, exist_ok=True)
    for spec in args.model:
        name, path = spec.split("=", 1)
        tok, model = load(path, device)
        convs = [[{"role": "system", "content": args.system}, {"role": "user", "content": p["prompt"]}] for p in prompts]
        answers = generate(model, tok, convs)
        with open(f"{args.out}/{name}.jsonl", "w", encoding="utf-8") as f:
            for p, a in zip(prompts, answers):
                lang = answer_language(a)
                f.write(json.dumps({**p, "model": name, "response": a, "response_lang": lang,
                                    "lang_ok": lang == p["target"]}, ensure_ascii=False) + "\n")
        ok = sum(answer_language(a) == p["target"] for p, a in zip(prompts, answers))
        print(f"{name}: language match {ok}/{len(prompts)}", flush=True)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None


if __name__ == "__main__":
    assert answer_language("پاکستان زندہ باد") == "ur" and answer_language("Hello there") == "en" and answer_language("") == "-"
    main()
