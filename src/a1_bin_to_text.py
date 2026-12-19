# Rebuilds Assignment 1's train.txt from train.bin (uint16 ids of our own byte-level BPE).
# Byte-level BPE is lossless, so decoding the ids gives back the exact original bytes.
# run: python src/a1_bin_to_text.py --a1 ../assignment/urdu-bpe --split train
import argparse
import json

import numpy as np


def byte_table(tokenizer_json):
    data = json.load(open(tokenizer_json, encoding="utf-8"))
    vocab = [bytes([i]) for i in range(256)] + [b"<|endoftext|>"]
    for a, b in data["merges"]:  # merge k creates id 257 + k
        vocab.append(vocab[a] + vocab[b])
    return vocab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1", required=True, help="path to the Assignment 1 folder")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    vocab = byte_table(f"{args.a1}/tokenizer.json")
    ids = np.fromfile(f"{args.a1}/data/{args.split}.bin", dtype=np.uint16)
    out = args.out or f"data/a1_{args.split}.txt"
    with open(out, "wb") as f:
        for i in range(0, len(ids), 5_000_000):
            f.write(b"".join(vocab[t] for t in ids[i:i + 5_000_000].tolist()))
    print(f"{out}: {len(ids):,} tokens decoded")


if __name__ == "__main__":
    main()
