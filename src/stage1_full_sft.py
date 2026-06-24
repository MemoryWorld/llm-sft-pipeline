"""
Stage 1: Full-parameter SFT on 100k ultrachat samples.

Expected loss curve: steep drop in first ~5-10% of steps (lr warmup ends,
model quickly adapts from instruction-tuned baseline), then smooth cosine tail.

Usage:
    python src/stage1_full_sft.py --config configs/full_sft.yaml
"""

import argparse
import yaml
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from data import load_ultrachat, format_chat


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(cfg["output_dir"], exist_ok=True)

    print(f"[Stage 1] Loading tokenizer from {cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Stage 1] Loading train dataset ({cfg['max_samples']} samples)")
    train_ds = load_ultrachat(cfg["dataset_split"], tokenizer, cfg["max_samples"])
    eval_ds = load_ultrachat(
        cfg["eval_dataset_split"], tokenizer, cfg.get("eval_max_samples", 2000)
    )

    # Apply chat template
    train_ds = train_ds.map(lambda x: format_chat(x, tokenizer), remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(lambda x: format_chat(x, tokenizer), remove_columns=eval_ds.column_names)

    print(f"[Stage 1] Loading model from {cfg['model_name']}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if _flash_available() else "eager",
    )

    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()

    training_args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        weight_decay=cfg.get("weight_decay", 0.01),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        bf16=cfg.get("bf16", True),
        fp16=False,
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        eval_steps=cfg["eval_steps"],
        eval_strategy="steps",
        save_total_limit=cfg.get("save_total_limit", 2),
        load_best_model_at_end=cfg.get("load_best_model_at_end", False),
        dataloader_num_workers=cfg.get("dataloader_num_workers", 4),
        report_to=cfg.get("report_to", "none"),
        run_name=cfg.get("run_name", "full_sft"),
        max_seq_length=cfg["max_seq_length"],
        dataset_text_field="text",
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )

    print("[Stage 1] Starting full-parameter SFT...")
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[Stage 1] Done. Model saved to {cfg['output_dir']}")


def _flash_available() -> bool:
    try:
        import flash_attn
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
