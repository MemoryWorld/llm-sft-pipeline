"""
Stage 2: LoRA SFT on 20k ultrachat samples.

Loads from Stage 1 checkpoint (or base model if skipping Stage 1).
LoRA only trains ~0.5% of params so we use a higher lr and more epochs.

Usage:
    python src/stage2_lora_sft.py --config configs/lora_sft.yaml
"""

import argparse
import yaml
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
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

    print(f"[Stage 2] Loading tokenizer from {cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Stage 2] Loading datasets — train {cfg['max_samples']}, eval {cfg.get('eval_max_samples', 1000)}")
    train_ds = load_ultrachat(cfg["dataset_split"], tokenizer, cfg["max_samples"])
    eval_ds = load_ultrachat(
        cfg["eval_dataset_split"], tokenizer, cfg.get("eval_max_samples", 1000)
    )
    train_ds = train_ds.map(lambda x: format_chat(x, tokenizer), remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(lambda x: format_chat(x, tokenizer), remove_columns=eval_ds.column_names)

    print(f"[Stage 2] Loading base model from {cfg['model_name']}")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2" if _flash_available() else "eager",
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["lora_target_modules"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if cfg.get("gradient_checkpointing", True):
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    training_args = SFTConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        weight_decay=cfg.get("weight_decay", 0.0),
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
        run_name=cfg.get("run_name", "lora_sft"),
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

    print("[Stage 2] Starting LoRA SFT...")
    trainer.train()

    # Save LoRA adapters
    model.save_pretrained(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[Stage 2] LoRA adapters saved to {cfg['output_dir']}")

    # Optionally merge and save full model
    merge_dir = cfg["output_dir"] + "_merged"
    print(f"[Stage 2] Merging LoRA weights into full model -> {merge_dir}")
    merged = model.merge_and_unload()
    merged.save_pretrained(merge_dir)
    tokenizer.save_pretrained(merge_dir)
    print(f"[Stage 2] Merged model saved to {merge_dir}")


def _flash_available() -> bool:
    try:
        import flash_attn
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
