#!/bin/bash
# Stage 2: LoRA SFT (20k samples, ~1-2h on RTX 5090)
set -e
cd "$(dirname "$0")/.."
source .venv/bin/activate

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT="llm-sft-pipeline"
export PYTHONPATH="$PWD/src:$PYTHONPATH"

python src/stage2_lora_sft.py --config configs/lora_sft.yaml
