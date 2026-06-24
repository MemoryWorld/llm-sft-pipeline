#!/bin/bash
# Stage 3: GRPO RL on hard samples (~30min-1h on RTX 5090)
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT="llm-sft-pipeline"
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python src/stage3_grpo.py --config configs/grpo.yaml
