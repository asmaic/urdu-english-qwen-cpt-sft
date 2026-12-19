# Stage 1b: builds the bilingual SFT (instruction tuning) dataset in chat format.
#
# Every example is a list of chat messages (system / user / assistant). train_sft.py renders them with
# Qwen's ChatML template, so the model learns where a turn starts and ends.
#
# Sources (all open licences, see docs/DATA_CARD.md):
#   Urdu     large-traversaal/urdu-instruct (native Urdu, 7 task types), CohereForAI/aya_dataset Urdu (human-written),
#            Urdu Alpaca (machine-translated), XL-Sum Urdu (BBC Urdu summaries)
#   English  yahma/alpaca-cleaned, aya_dataset English (human-written), XL-Sum English
#   Both     FLORES-200 *dev* split, both directions (the *devtest* split is kept for evaluation only)
# 10% of the examples are joined into two-turn conversations in one language, to teach turn-taking.
#
# run: python src/prepare_sft.py
import argparse
import json
import os
import random
from collections import Counter

import pyarrow.parquet as pq
import regex
from huggingface_hub import hf_hub_download

from chat_format import SYSTEM
from normalize import normalize

SEED = 42
URDU = regex.compile(r"[؀-ۿݐ-ݿ]")
LETTER = regex.compile(r"\p{L}")
CACHE = "data/hf"


def urdu_share(text):
    letters = len(LETTER.findall(text))
    return len(URDU.findall(text)) / letters if letters else 0.0


def lang_of(text):
    return "ur" if urdu_share(text) >= 0.5 else "en"


def parquet(repo, path, revision=None, columns=None):
    p = hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=f"{CACHE}/{repo.replace('/', '__')}")
    return pq.read_table(p, columns=columns).to_pylist()


def ex(user, assistant, source):
    user, assistant = user.strip(), assistant.strip()
    if urdu_share(user + assistant) > 0.2:  # Assignment 1 normalizer for anything with Urdu in it
        user, assistant = normalize(user), normalize(assistant)
    return {"user": user, "assistant": assistant, "source": source}


def take(rows, n, rng):
    rows = list(rows)
    rng.shuffle(rows)
    return rows[:n]


def urdu_instruct(rng, per_cat, n_trans):
    rows = parquet("large-traversaal/urdu-instruct", "data/train-00000-of-00001.parquet")
    out = []
    for cat in sorted({r["category"] for r in rows}):
        n = n_trans if cat == "translation" else per_cat
        for r in take([r for r in rows if r["category"] == cat], n, rng):
            # its reasoning answers use English labels; Urdu labels avoid teaching code-switching
            a = r["output"].replace("Reasoning:", "وضاحت:").replace("Answer:", "جواب:")
            out.append(ex(r["instruction"], a, f"urdu-instruct/{cat}"))
    return out


def aya(rng, n_en):
    rows = parquet("CohereForAI/aya_dataset", "data/train-00000-of-00001.parquet",
                   columns=["inputs", "targets", "language"])
    ur = [ex(r["inputs"], r["targets"], "aya/ur") for r in rows if r["language"] == "Urdu"]
    en = [ex(r["inputs"], r["targets"], "aya/en") for r in take([r for r in rows if r["language"] == "English"], n_en, rng)]
    return ur + en


def urdu_alpaca(rng, n):
    rows = parquet("Telugu-LLM-Labs/urdu_alpaca_yahma_cleaned_filtered", "data/train-00000-of-00001.parquet")
    out = []
    for r in take(rows, n * 2, rng):
        user = r["urdu_instruction"] + ("\n\n" + r["urdu_input"] if r["urdu_input"].strip() else "")
        if r["urdu_output"].strip() and urdu_share(r["urdu_output"]) >= 0.6:
            out.append(ex(user, r["urdu_output"], "urdu-alpaca"))
    return out[:n]


def english_alpaca(rng, n):
    p = hf_hub_download("yahma/alpaca-cleaned", "alpaca_data_cleaned.json", repo_type="dataset",
                        local_dir=f"{CACHE}/yahma__alpaca-cleaned")
    rows = json.load(open(p))
    return [ex(r["instruction"] + ("\n\n" + r["input"] if r["input"].strip() else ""), r["output"], "alpaca/en")
            for r in take(rows, n, rng) if r["output"].strip()]


SUM_PROMPT = {"ur": "مندرجہ ذیل خبر کا دو تین جملوں میں خلاصہ لکھیں:\n\n{}",
              "en": "Summarize the following news article in 2-3 sentences:\n\n{}"}


def xlsum_rows(lang, split):
    name = {"ur": "urdu", "en": "english"}[lang]
    files = {"ur": {"train": ["train/0000"], "test": ["test/0000"]},
             "en": {"train": ["train/0000"], "test": ["test/0000"]}}[lang][split]
    rows = []
    for f in files:
        rows += parquet("csebuetnlp/xlsum", f"{name}/{f}.parquet", revision="refs/convert/parquet",
                        columns=["id", "text", "summary"])
    return [r for r in rows if 400 <= len(r["text"]) <= 2000]


def xlsum(rng, lang, n):
    return [ex(SUM_PROMPT[lang].format(r["text"]), r["summary"], f"xlsum/{lang}") for r in take(xlsum_rows(lang, "train"), n, rng)]


TRANS_PROMPT = {"en2ur": "Translate the following sentence into Urdu:\n\n{}",
                "ur2en": "مندرجہ ذیل جملے کا انگریزی میں ترجمہ کریں:\n\n{}"}


def flores(split):
    return parquet("mteb/flores", f"{split}.parquet", columns=["eng_Latn", "urd_Arab"])


def flores_sft():
    out = []
    for r in flores("dev"):
        out.append(ex(TRANS_PROMPT["en2ur"].format(r["eng_Latn"]), r["urd_Arab"], "flores-dev/en2ur"))
        out.append(ex(TRANS_PROMPT["ur2en"].format(r["urd_Arab"]), r["eng_Latn"], "flores-dev/ur2en"))
    return out


def to_messages(turns):
    msgs = [{"role": "system", "content": SYSTEM}]
    for t in turns:
        msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant"]}]
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--urdu-instruct-per-cat", type=int, default=1100)
    ap.add_argument("--urdu-instruct-translation", type=int, default=1000)
    ap.add_argument("--urdu-alpaca", type=int, default=3000)
    ap.add_argument("--english-alpaca", type=int, default=6000)
    ap.add_argument("--aya-english", type=int, default=1500)
    ap.add_argument("--xlsum-ur", type=int, default=1500)
    ap.add_argument("--xlsum-en", type=int, default=1000)
    ap.add_argument("--multi-turn", type=float, default=0.10)
    ap.add_argument("--val", type=float, default=0.02)
    ap.add_argument("--eval", default="data/eval_prompts.jsonl", help="evaluation prompts to keep out of training")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(SEED)

    pool = (urdu_instruct(rng, args.urdu_instruct_per_cat, args.urdu_instruct_translation) + aya(rng, args.aya_english)
            + urdu_alpaca(rng, args.urdu_alpaca) + english_alpaca(rng, args.english_alpaca)
            + xlsum(rng, "ur", args.xlsum_ur) + xlsum(rng, "en", args.xlsum_en) + flores_sft())
    # decontamination: drop anything that overlaps the evaluation set (built by make_eval_set.py)
    eval_keys = []
    if os.path.exists(args.eval):
        for l in open(args.eval, encoding="utf-8"):
            it = json.loads(l)
            eval_keys += [it["prompt"].split("\n")[-1][:60], it["reference"][:60]]
    n_pool = len(pool)
    pool = [e for e in pool if not any(k in e["user"] or k in e["assistant"] for k in eval_keys)]
    print(f"dropped {n_pool - len(pool)} examples that overlap the evaluation set")
    # drop empty and exact-duplicate prompts
    seen, examples = set(), []
    for e in pool:
        if e["user"] and e["assistant"] and e["user"] not in seen:
            seen.add(e["user"])
            examples.append(e)
    rng.shuffle(examples)

    # join pairs of same-language examples into two-turn chats
    convs, waiting = [], {}
    n_multi = int(len(examples) * args.multi_turn)
    for e in examples:
        lang = lang_of(e["user"])
        if n_multi > 0 and not e["source"].startswith(("xlsum", "flores")):
            if lang in waiting:
                convs.append([waiting.pop(lang), e])
                n_multi -= 2
                continue
            waiting[lang] = e
            continue
        convs.append([e])
    convs += [[e] for e in waiting.values()]
    rng.shuffle(convs)

    stats = Counter()
    n_val = int(len(convs) * args.val)
    for split, part in (("val", convs[:n_val]), ("train", convs[n_val:])):
        with open(f"{args.out}/{split}.jsonl", "w", encoding="utf-8") as f:
            for turns in part:
                rec = {"messages": to_messages(turns), "sources": [t["source"] for t in turns],
                       "lang": lang_of(turns[0]["user"])}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats[f"{split}/conversations"] += 1
                stats[f"{split}/turns={len(turns)}"] += 1
                stats[f"{split}/lang={rec['lang']}"] += 1
                for t in turns:
                    stats[f"{split}/source={t['source'].split('/')[0]}"] += 1
                    stats[f"{split}/task={t['source']}"] += 1
    with open(f"{args.out}/sft_stats.json", "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
