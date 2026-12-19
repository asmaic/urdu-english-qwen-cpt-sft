# Stage 2: continual pre-training (CPT) of Qwen2.5-0.5B on a Urdu/English mix with LoRA.
#
# The objective is plain next-token prediction. The mix is set by token count, not by documents:
# with --tokens 12000000 --urdu-ratio 0.75 the model sees exactly 9 M Urdu and 3 M English tokens.
# Each 1024-token block comes from one language, blocks are shuffled together with a fixed seed.
# Validation loss is logged separately for Urdu and English, so forgetting shows up during training.
#
# run: python src/train_cpt.py --data data/cpt --urdu-ratio 0.75 --tokens 12000000 --out out/cpt-75
import argparse
import json
import os
import random
import time

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer,
                          TrainerCallback, TrainingArguments)

SEED = 42


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)["text"]


def blocks(tok, path, n_tokens, block):
    """Tokenizes documents (EOS between them) until n_tokens, cut into fixed-size blocks."""
    out, buf, total = [], [], 0
    batch = []
    for text in read_texts(path):
        batch.append(text)
        if len(batch) < 256:
            continue
        for ids in tok(batch, add_special_tokens=False)["input_ids"]:
            buf.extend(ids + [tok.eos_token_id])
        batch = []
        while len(buf) >= block and total < n_tokens:
            out.append(buf[:block])
            buf = buf[block:]
            total += block
        if total >= n_tokens:
            break
    if total < n_tokens and batch:  # leftovers
        for ids in tok(batch, add_special_tokens=False)["input_ids"]:
            buf.extend(ids + [tok.eos_token_id])
        while len(buf) >= block and total < n_tokens:
            out.append(buf[:block])
            buf = buf[block:]
            total += block
    if total < n_tokens:
        print(f"warning: {path} only has {total:,} tokens, wanted {n_tokens:,}")
    return out


class Throughput(TrainerCallback):
    def __init__(self, tokens_per_step):
        self.tps, self.t0 = tokens_per_step, None

    def on_step_begin(self, args, state, control, **kw):
        if self.t0 is None and state.global_step == 5:
            self.t0, self.s0 = time.time(), state.global_step

    def on_log(self, args, state, control, logs=None, **kw):
        if self.t0 and logs is not None and state.global_step > self.s0:
            logs["tokens_per_sec"] = round((state.global_step - self.s0) * self.tps / (time.time() - self.t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--data", default="data/cpt")
    ap.add_argument("--urdu-ratio", type=float, required=True)
    ap.add_argument("--tokens", type=int, default=12_000_000, help="total training tokens")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--val-blocks", type=int, default=48, help="per language, for the logged eval loss")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=40)
    args = ap.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)

    tok = AutoTokenizer.from_pretrained(args.base)
    n_ur = int(args.tokens * args.urdu_ratio)
    ur = blocks(tok, f"{args.data}/urdu_train.jsonl", n_ur, args.block)
    en = blocks(tok, f"{args.data}/english_train.jsonl", args.tokens - n_ur, args.block) if n_ur < args.tokens else []
    train = ur + en
    random.Random(SEED).shuffle(train)
    val = {"urdu": blocks(tok, f"{args.data}/urdu_val.jsonl", args.val_blocks * args.block, args.block),
           "english": blocks(tok, f"{args.data}/english_val.jsonl", args.val_blocks * args.block, args.block)}
    print(f"train blocks: urdu {len(ur):,}, english {len(en):,} ({len(ur) / max(1, len(train)):.1%} urdu)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    to_ds = lambda b: Dataset.from_dict({"input_ids": b})
    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        num_train_epochs=1, weight_decay=0.0, max_grad_norm=1.0, fp16=torch.cuda.is_available(),
        logging_steps=5, eval_strategy="steps", eval_steps=args.eval_every, save_strategy="no",
        report_to="none", seed=SEED, dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=to_ds(train),
                      eval_dataset={k: to_ds(v) for k, v in val.items()},
                      data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
                      callbacks=[Throughput(args.batch * args.accum * args.block)])
    trainer.evaluate()  # step-0 point for the loss curves
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(f"{args.out}/adapter")
    merged = model.merge_and_unload()
    merged.to(torch.bfloat16).save_pretrained(f"{args.out}/merged")
    tok.save_pretrained(f"{args.out}/merged")
    with open(f"{args.out}/train_log.json", "w") as f:
        json.dump({"args": vars(args), "train_blocks": {"urdu": len(ur), "english": len(en)},
                   "minutes": round(minutes, 1), "log_history": trainer.state.log_history}, f, indent=1)
    print(f"done in {minutes:.1f} min")


if __name__ == "__main__":
    main()
