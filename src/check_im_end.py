# Measures the <|im_end|> embedding row behind the "never stops talking" bug (report, section 6).
# In base Qwen2.5-0.5B the row is a near-copy of thousands of other rows (unused or rare tokens), and the output layer
# is the same matrix (tied embeddings), so <|im_end|> cannot stand out. In Qwen-Instruct and after our SFT it is distinct.
# run: python src/check_im_end.py Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-0.5B-Instruct models/sft-cpt75
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

for path in sys.argv[1:]:
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    emb = model.get_input_embeddings().weight.detach()
    row = AutoTokenizer.from_pretrained(path).convert_tokens_to_ids("<|im_end|>")
    cos = F.cosine_similarity(emb, emb[row][None], dim=1)
    near = int((cos > 0.995).sum()) - 1  # minus the row itself
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    print(f"{path}: {near:,} other rows with cosine > 0.995 to <|im_end|>; tied embeddings: {tied}")
