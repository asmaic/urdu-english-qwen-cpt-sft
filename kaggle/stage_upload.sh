#!/bin/sh
# Stages the two private Kaggle datasets the GPU pipeline reads, then uploads new versions.
#   uq-code: src/*.py + data/eval_prompts.jsonl        uq-data: data/cpt/* + data/sft/* (flat, no name clashes)
# first time: kaggle datasets create -p kaggle/upload/code   (and the same for data)
set -e
U=kaggle/upload
rm -rf $U && mkdir -p $U/code $U/data
cp src/*.py data/eval_prompts.jsonl $U/code/
ln data/cpt/*.jsonl data/cpt/cpt_clean_stats.json data/sft/*.jsonl data/sft/sft_stats.json $U/data/
echo '{"title": "uq-code", "id": "'"$KAGGLE_USER"'/uq-code", "licenses": [{"name": "MIT"}]}' > $U/code/dataset-metadata.json
echo '{"title": "uq-data", "id": "'"$KAGGLE_USER"'/uq-data", "licenses": [{"name": "other"}]}' > $U/data/dataset-metadata.json
kaggle datasets version -p $U/code -m "update code"
kaggle datasets version -p $U/data -m "update data"
