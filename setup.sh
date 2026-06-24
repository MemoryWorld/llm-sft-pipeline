#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=== Creating virtual environment ==="
python3 -m venv .venv
source .venv/bin/activate

echo "=== Upgrading pip ==="
pip install --upgrade pip

echo "=== Installing dependencies ==="
pip install -r requirements.txt

echo "=== Optional: install flash-attn for faster attention ==="
echo "Run manually if needed: pip install flash-attn --no-build-isolation"

echo ""
echo "=== Setup complete ==="
echo "Activate with: source .venv/bin/activate"
echo ""
echo "Training pipeline:"
echo "  Stage 1 (Full SFT):  python src/stage1_full_sft.py --config configs/full_sft.yaml"
echo "  Stage 2 (LoRA SFT):  python src/stage2_lora_sft.py --config configs/lora_sft.yaml"
echo "  Find hard samples:   python src/find_hard.py --config configs/lora_sft.yaml"
echo "  Stage 3 (GRPO RL):   python src/stage3_grpo.py --config configs/grpo.yaml"
