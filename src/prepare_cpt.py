# Stage 1a: builds the continual pre-training (CPT) data.
#
# Urdu: starts from the Assignment 1 corpus (already normalized, line-deduplicated and split by document)
# and adds the cleaning that Assignment 1 listed as missing in its data card:
#   1. strip HTML tags/entities, URLs and e-mail addresses
#   2. remove malformed Unicode (U+FFFD replacement chars, private-use and unassigned code points)
#   3. collapse noise runs ("-------", "۔۔۔۔۔", "!!!!!") to at most 3 characters
#   4. re-normalize with the Assignment 1 normalizer and re-check length / Urdu share
#   5. near-duplicate removal with MinHash LSH (5-word shingles, Jaccard >= 0.8); Assignment 1 only removed exact copies
#   6. decontamination: drop validation documents that are near-duplicates of any training document
# English replay: FineWeb-Edu documents, disjoint sets for training and validation.
#
# Output (data/cpt/):
#   urdu_train.jsonl  urdu_val.jsonl  english_train.jsonl  english_val.jsonl   one {"text": ...} per line
#   cpt_clean_stats.json                                                       counts for the report/data card
# The Urdu/English ratio is applied in train_cpt.py by token count, so one file set serves every mix.
#
# run: python src/prepare_cpt.py --a1 ../assignment/urdu-bpe
import argparse
import html
import json
import os
import random
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool

import regex
from datasketch import MinHash, MinHashLSH

from normalize import normalize

EOT = "<|endoftext|>"
SEED = 42
URDU = regex.compile(r"[؀-ۿݐ-ݿ]")
LETTER = regex.compile(r"\p{L}")
TAG = re.compile(r"<[^>\n]{1,200}>")
URL = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+\.\w+")
NOISE_RUN = regex.compile(r"([^\p{L}\p{N}\s])\1{3,}")  # 4+ repeats of the same symbol
NUM_PERM, SHINGLE, THRESHOLD = 128, 5, 0.8


def urdu_share(text):
    letters = len(LETTER.findall(text))
    return len(URDU.findall(text)) / letters if letters else 0.0


def bad_char(c):
    cat = unicodedata.category(c)
    return c == "�" or cat in ("Co", "Cn", "Cs")


def clean(text):
    """Returns (cleaned text, chars removed per step)."""
    removed = {}
    n = len(text)
    text = TAG.sub(" ", html.unescape(text))
    removed["html"] = n - len(text) if n > len(text) else 0
    n = len(text)
    text = URL.sub(" ", text)
    removed["url_email"] = n - len(text)
    n = len(text)
    text = "".join(c for c in text if not bad_char(c))
    removed["bad_unicode"] = n - len(text)
    n = len(text)
    text = NOISE_RUN.sub(lambda m: m.group(1) * 3, text)
    removed["noise_runs"] = n - len(text)
    n = len(text)
    text = normalize(text)
    removed["renormalize"] = n - len(text)
    return text, removed


def minhash(text):
    words = text.split()
    shingles = {" ".join(words[i:i + SHINGLE]).encode() for i in range(max(1, len(words) - SHINGLE + 1))}
    m = MinHash(num_perm=NUM_PERM, seed=SEED)
    m.update_batch(list(shingles))
    return m


def process(doc):
    text, removed = clean(doc)
    keep = len(text) >= 200 and urdu_share(text) >= 0.7
    return text, removed, keep, (minhash(text) if keep else None)


def read_docs(path):
    with open(path, encoding="utf-8") as f:
        buf = f.read()
    return [d for d in buf.split(EOT) if d.strip()]


def write_jsonl(path, texts):
    with open(path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")


def urdu(args, stats):
    train_docs = read_docs(args.urdu_train)
    val_docs = read_docs(f"{args.a1}/data/val.txt")
    stats["urdu/a1_train_docs"], stats["urdu/a1_val_docs"] = len(train_docs), len(val_docs)
    stats["urdu/a1_train_chars"] = sum(map(len, train_docs))

    lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
    kept = []
    with Pool() as pool:
        for i, (text, removed, keep, m) in enumerate(pool.imap(process, train_docs, chunksize=64)):
            for k, v in removed.items():
                stats[f"urdu/removed_chars/{k}"] += v
            if not keep:
                stats["urdu/dropped_docs/short_or_not_urdu"] += 1
                continue
            if lsh.query(m):
                stats["urdu/dropped_docs/near_duplicate"] += 1
                stats["urdu/removed_chars/near_duplicate"] += len(text)
                continue
            lsh.insert(str(len(kept)), m)
            kept.append(text)
            if i % 50_000 == 0:
                print(f"{i:,} docs, kept {len(kept):,}", flush=True)
        val = []
        for text, removed, keep, m in pool.imap(process, val_docs, chunksize=64):
            if not keep:
                continue
            if lsh.query(m):
                stats["urdu/val_dropped_contaminated"] += 1
                continue
            val.append(text)

    stats["urdu/train_docs_kept"], stats["urdu/val_docs_kept"] = len(kept), len(val)
    stats["urdu/train_chars_kept"] = sum(map(len, kept))
    # a shuffled subset is enough for our token budget; it keeps the upload small
    random.Random(SEED).shuffle(kept)
    subset, chars = [], 0
    for t in kept:
        if chars >= args.urdu_chars:
            break
        subset.append(t)
        chars += len(t)
    stats["urdu/subset_docs"], stats["urdu/subset_chars"] = len(subset), chars
    stats["urdu/subset_words"] = sum(len(t.split()) for t in subset)
    write_jsonl(f"{args.out}/urdu_train.jsonl", subset)
    write_jsonl(f"{args.out}/urdu_val.jsonl", val)


def english(args, stats):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    train, val, chars = [], [], 0
    for row in ds:
        text = row["text"].strip()
        if len(text) < 500 or row.get("language", "en") != "en":
            continue
        if len(val) < args.english_val_docs:
            val.append(text)  # the first docs go to validation, so train and val never share a doc
            continue
        train.append(text)
        chars += len(text)
        if chars >= args.english_chars:
            break
    stats["english/train_docs"], stats["english/train_chars"] = len(train), chars
    stats["english/train_words"] = sum(len(t.split()) for t in train)
    stats["english/val_docs"] = len(val)
    write_jsonl(f"{args.out}/english_train.jsonl", train)
    write_jsonl(f"{args.out}/english_val.jsonl", val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1", required=True, help="Assignment 1 folder (for val.txt)")
    ap.add_argument("--urdu-train", default="data/a1_train.txt", help="made by src/a1_bin_to_text.py")
    ap.add_argument("--out", default="data/cpt")
    ap.add_argument("--urdu-chars", type=int, default=120_000_000, help="size of the Urdu subset kept for training")
    ap.add_argument("--english-chars", type=int, default=160_000_000)
    ap.add_argument("--english-val-docs", type=int, default=1000)
    ap.add_argument("--skip-english", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    stats = Counter()
    urdu(args, stats)
    if not args.skip_english:
        english(args, stats)
    with open(f"{args.out}/cpt_clean_stats.json", "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=1)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    # quick self-check of the cleaning rules
    t, r = clean("<p>پاکستان&nbsp;زندہ باد</p> https://x.pk/a ---------- ۔۔۔۔۔۔ �")
    assert "<p>" not in t and "http" not in t and "�" not in t and "-----" not in t and "۔۔۔۔" not in t, t
    main()
