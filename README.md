# llm-sft-pipeline

Three-stage LLM fine-tuning pipeline on RTX 5090 (32GB VRAM):

1. **Full-param SFT** — 100k samples, Qwen2.5-7B-Instruct
2. **LoRA SFT** — 20k samples, r=64
3. **GRPO RL** — hard samples (top 20% by loss), ROUGE-L reward

Dataset: [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (~207k train, 23k test)

## Setup

```bash
bash setup.sh
source .venv/bin/activate
```

## Pipeline

```bash
# Stage 1: Full SFT (~8-12h)
bash scripts/run_stage1.sh

# Stage 2: LoRA SFT (~1-2h)
bash scripts/run_stage2.sh

# Find hard samples (~30min)
bash scripts/run_find_hard.sh

# Stage 3: GRPO RL (~30min-1h)
bash scripts/run_stage3.sh
```

## Expected Loss Curves

- **Full SFT**: steep drop in first ~500 steps (warmup ends, peak lr hits), smooth cosine tail
- **LoRA SFT**: similar shape, higher initial lr (5e-5 vs 2e-5), 3 epochs
- **GRPO**: reward increases gradually, KL stays bounded

## Hardware Requirements

| Stage | VRAM | Notes |
|-------|------|-------|
| Full SFT | ~28GB | grad_ckpt + bf16 + bs=2 |
| LoRA SFT | ~18GB | only adapters in optimizer |
| find_hard | ~14GB | inference only |
| GRPO | ~28GB | policy + ref model |

## Config Tweaks

All hyperparameters in `configs/`. Key knobs:

- `configs/full_sft.yaml`: `max_samples`, `learning_rate`, `num_train_epochs`
- `configs/lora_sft.yaml`: `lora_r`, `lora_alpha`, `max_samples`
- `configs/grpo.yaml`: `num_generations`, `kl_coef`, `temperature`

Skip Stage 1 by setting `model_name: Qwen/Qwen2.5-7B-Instruct` in `configs/lora_sft.yaml`.
