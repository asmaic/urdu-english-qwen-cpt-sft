# Stage 3: supervised fine-tuning (SFT) with TRL on ChatML conversations, LoRA on all linear layers.
#
# --base is either the original Qwen/Qwen2.5-0.5B ("direct SFT") or a merged CPT checkpoint ("CPT -> SFT").
# Both runs use the same data, hyperparameters and seed, so the only difference is the starting point.
# The loss is computed on assistant tokens only (assistant_only_loss), for every assistant turn.
#
# run: python src/train_sft.py --base out/cpt-75/merged --out out/sft-cpt75
import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from chat_format import CHATML


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N conversations (smoke tests)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.chat_template = CHATML
    tok.pad_token = "<|endoftext|>"

    ds = load_dataset("json", data_files={"train": f"{args.data}/train.jsonl", "val": f"{args.data}/val.jsonl"})
    if args.limit:
        ds["train"], ds["val"] = ds["train"].select(range(args.limit)), ds["val"].select(range(min(args.limit, len(ds["val"]))))
    # drop (not truncate) conversations that are too long, so no answer is cut in half
    n_before = {k: len(v) for k, v in ds.items()}
    n_tokens = lambda msgs: len(tok(tok.apply_chat_template(msgs, tokenize=False)).input_ids)
    ds = ds.filter(lambda r: n_tokens(r["messages"]) <= args.max_len)
    dropped = {k: n_before[k] - len(v) for k, v in ds.items()}
    print(f"conversations: {dict((k, len(v)) for k, v in ds.items())}, dropped as too long: {dropped}", flush=True)
    ds = ds.remove_columns([c for c in ds["train"].column_names if c != "messages"])

    cfg = SFTConfig(
        output_dir=args.out, max_length=args.max_len, assistant_only_loss=True, packing=False,
        train_sampling_strategy="group_by_length",  # batches of similar length = less padding
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accum, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=0.03,
        num_train_epochs=args.epochs, max_grad_norm=1.0, fp16=torch.cuda.is_available(),
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5, eval_strategy="steps", eval_steps=50, save_strategy="no", report_to="none", seed=42,
        model_init_kwargs={"dtype": torch.float32})
    trainer = SFTTrainer(model=args.base, args=cfg, train_dataset=ds["train"], eval_dataset=ds["val"],
                         processing_class=tok,
                         peft_config=LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                                target_modules="all-linear", task_type="CAUSAL_LM"))
    # In the base model the <|im_start|>/<|im_end|> embedding rows were never trained: they are near-copies (cosine > 0.995)
    # of ~3,000 unused or rare rows (src/check_im_end.py), and the output layer shares them (tied weights), so <|im_end|>
    # cannot stand out from those rows, almost never wins a greedy decode, and the model does not stop.
    # LoRA cannot change that, so we also train these two rows (and only them).
    emb = trainer.model.get_input_embeddings().weight
    assert emb is trainer.model.get_output_embeddings().weight, "expected tied input/output embeddings"
    rows = torch.zeros(emb.shape[0], 1, device=emb.device)
    rows[tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>"])] = 1
    emb.requires_grad_(True)
    emb.register_hook(lambda g: g * rows)  # all other rows get zero gradient; weight decay is 0, so they stay unchanged
    trainer.evaluate()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    os.makedirs(args.out, exist_ok=True)
    trainer.model.save_pretrained(f"{args.out}/adapter", save_embedding_layers=True)  # adapter + the two trained rows
    merged = trainer.model.merge_and_unload()
    merged.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
    merged.generation_config.pad_token_id = tok.pad_token_id
    merged.to(torch.bfloat16).save_pretrained(f"{args.out}/merged")
    tok.save_pretrained(f"{args.out}/merged")
    with open(f"{args.out}/train_log.json", "w") as f:
        json.dump({"args": vars(args), "conversations": {k: len(v) for k, v in ds.items()}, "dropped_too_long": dropped,
                   "minutes": round(minutes, 1), "log_history": trainer.state.log_history}, f, indent=1)
    print(f"done in {minutes:.1f} min")


if __name__ == "__main__":
    main()
