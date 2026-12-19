# Stage 4c: LLM-as-a-Judge. A larger open model grades every answer against the reference answer.
#
# Judge: Qwen3-14B (a newer and 28x larger model than the ones being graded), 4-bit, greedy decoding, thinking off.
# Each answer gets three 1-5 scores; "overall" is their mean:
#   correctness  - facts / meaning match the reference and the question (no invented details)
#   fluency      - natural, grammatical text in the expected language (1 if wrong language or gibberish)
#   instruction  - does what was asked (task, format, length)
# Pointwise grading (one answer at a time), so there is no position bias between models.
# The judge never sees which model wrote an answer.
#
# run: python src/eval_judge.py --gen results/generations --out results/judge.jsonl
import argparse
import glob
import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

TASK = {"qa": "question answering", "summarization": "news summarization", "translation": "translation"}
LANG = {"ur": "Urdu", "en": "English"}
RUBRIC = """You are a strict and fair evaluator of a bilingual Urdu-English AI assistant.
Grade the assistant's answer to the user's request. A reference answer is given; the answer does not have to match it word for word, but it must be correct and complete.

Task type: {task}
The answer must be written in: {target}

[User request]
{prompt}

[Reference answer]
{reference}

[Assistant answer]
{response}

Give three integer scores from 1 (very poor) to 5 (excellent):
- correctness: are the facts / meaning correct and consistent with the reference? Invented facts, wrong numbers or a wrong translation lower this score.
- fluency: is it natural, grammatical {target}? Give 1 if it is in the wrong language, empty, repetitive or gibberish.
- instruction: does it do what was asked (right task, format and length) without unrelated text?

Reply with JSON only, no other text:
{{"correctness": <1-5>, "fluency": <1-5>, "instruction": <1-5>, "reason": "<one short sentence>"}}"""


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group())
        scores = {k: int(d[k]) for k in ("correctness", "fluency", "instruction")}
        if all(1 <= v <= 5 for v in scores.values()):
            return {**scores, "reason": str(d.get("reason", ""))}
    except (AttributeError, ValueError, KeyError, TypeError):
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="results/generations")
    ap.add_argument("--judge", default="Qwen/Qwen3-14B")
    ap.add_argument("--out", default="results/judge.jsonl")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-4bit", action="store_true", help="load in fp16/fp32 (local tests without bitsandbytes)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.judge, padding_side="left")
    quant = None if args.no_4bit else BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.judge, device_map="auto", dtype=torch.float16,
                                                 quantization_config=quant).eval()
    items = [json.loads(l) for f in sorted(glob.glob(f"{args.gen}/*.jsonl")) for l in open(f, encoding="utf-8")]
    msgs = [[{"role": "user", "content": RUBRIC.format(task=TASK[it["task"]], target=LANG[it["target"]], prompt=it["prompt"],
                                                         reference=it["reference"], response=it["response"][:2000] or "(empty)")}]
            for it in items]
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False) for m in msgs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths per batch = less padding
    raw = [None] * len(texts)
    with torch.no_grad():
        for b in range(0, len(order), args.batch):
            idx = order[b:b + args.batch]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=120, do_sample=False)
            for i, o in zip(idx, tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
                raw[i] = o
            print(f"{b + len(idx)}/{len(order)}", flush=True)
    n_bad = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for it, r in zip(items, raw):
            s = parse(r)
            n_bad += s is None
            rec = {"id": it["id"], "model": it["model"], "task": it["task"], "lang": it["lang"], "target": it["target"],
                   "lang_ok": it["lang_ok"], "judge_raw": r}
            if s:
                rec.update(s, overall=round((s["correctness"] + s["fluency"] + s["instruction"]) / 3, 3))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"judged {len(items)}, unparseable {n_bad}")


if __name__ == "__main__":
    assert parse('x {"correctness": 4, "fluency": 5, "instruction": 3, "reason": "ok"}')["fluency"] == 5
    assert parse("no json") is None
    main()
