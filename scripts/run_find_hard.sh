#!/bin/bash
# Find hard samples: evaluate LoRA model on test set, extract top-20% loss samples
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python src/find_hard.py \
    --config configs/lora_sft.yaml \
    --top_ratio 0.2 \
    --eval_samples 5000 \
    --output data/hard_samples.jsonl
