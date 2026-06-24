"""
Stage 3: GRPO (Group Relative Policy Optimization) on hard samples.

For each hard prompt, sample G completions, score with ROUGE-L vs reference answer,
compute group-relative advantage, update policy. KL penalty keeps it close to SFT model.

Usage:
    python src/stage3_grpo.py --config configs/grpo.yaml
"""

import argparse
import json
import os
import re
import yaml
import torch
from datasets import Dataset
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer
from rouge_score import rouge_scorer as rouge_scorer_lib


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def load_hard_dataset(path: str, tokenizer) -> Dataset:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            messages = item["messages"]
            # Separate prompt (all turns except last assistant) and reference answer
            if messages and messages[-1]["role"] == "assistant":
                reference = messages[-1]["content"]
                prompt_messages = messages[:-1]
            else:
                reference = ""
                prompt_messages = messages

            prompt_text = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            rows.append({"prompt": prompt_text, "reference": reference})
    return Dataset.from_list(rows)


def build_reward_fn(tokenizer):
    scorer = rouge_scorer_lib.RougeScorer(["rougeL"], use_stemmer=False)

    def reward_fn(completions, prompts, **kwargs):
        references = kwargs.get("reference", [""] * len(completions))
        rewards = []
        for completion, ref in zip(completions, references):
            if not completion or not completion.strip():
                rewards.append(-1.0)
                continue
            if not ref:
                # No reference: reward non-empty, reasonable-length responses
                n_tokens = len(completion.split())
                rewards.append(0.5 if 20 <= n_tokens <= 400 else 0.0)
                continue

            score = scorer.score(ref, completion)["rougeL"].fmeasure

            # Bonus: penalise repetition
            words = completion.lower().split()
            unique_ratio = len(set(words)) / max(len(words), 1)
            if unique_ratio < 0.4:
                score *= 0.5

            rewards.append(float(score))
        return rewards

    return reward_fn


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(cfg["output_dir"], exist_ok=True)

    print(f"[Stage 3] Loading tokenizer from {cfg['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[Stage 3] Loading hard samples from {cfg['hard_samples_path']}")
    dataset = load_hard_dataset(cfg["hard_samples_path"], tokenizer)
    print(f"  {len(dataset)} hard samples loaded")

    reward_fn = build_reward_fn(tokenizer)

    grpo_config = GRPOConfig(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"],
        warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        max_grad_norm=cfg.get("max_grad_norm", 0.1),
        bf16=cfg.get("bf16", True),
        fp16=False,
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg.get("save_total_limit", 2),
        report_to=cfg.get("report_to", "none"),
        run_name=cfg.get("run_name", "grpo"),
        # GRPO-specific
        num_generations=cfg.get("num_generations", 4),
        temperature=cfg.get("temperature", 0.8),
        top_p=cfg.get("top_p", 0.95),
        max_new_tokens=cfg.get("max_new_tokens", 512),
        kl_coef=cfg.get("kl_coef", 0.1),
    )

    trainer = GRPOTrainer(
        model=cfg["model_name"],
        args=grpo_config,
        reward_funcs=reward_fn,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("[Stage 3] Starting GRPO training on hard samples...")
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    print(f"[Stage 3] Done. Model saved to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
