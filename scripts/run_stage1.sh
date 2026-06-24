#!/bin/bash
# Stage 1: Full-parameter SFT (100k samples, ~8-12h on RTX 5090)
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT="llm-sft-pipeline"
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python src/stage1_full_sft.py --config configs/full_sft.yaml
