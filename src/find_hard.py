"""
Find hard samples: compute per-sample loss on the test set using the LoRA-merged model.
Samples with loss in the top `top_ratio` are "hard" and written to data/hard_samples.jsonl
for Stage 3 GRPO training.

Usage:
    python src/find_hard.py --config configs/lora_sft.yaml [--top_ratio 0.2] [--eval_samples 5000]
"""

import argparse
import json
import os
import yaml
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--top_ratio", type=float, default=0.2,
                        help="Top fraction of high-loss samples to keep as hard")
    parser.add_argument("--eval_samples", type=int, default=5000,
                        help="How many test samples to evaluate")
    parser.add_argument("--output", default="data/hard_samples.jsonl")
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


def compute_sample_loss(model, tokenizer, messages, max_length: int, device) -> float:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    enc = tokenizer(
        text,
        return_tensors="pt",
        max_length=max_length,
        truncation=True,
    )
    input_ids = enc["input_ids"].to(device)
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=input_ids)
    return out.loss.item()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    merged_dir = cfg["output_dir"] + "_merged"
    model_path = merged_dir if os.path.isdir(merged_dir) else cfg["output_dir"]
    print(f"[find_hard] Loading model from {model_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to(device).eval()

    print(f"[find_hard] Loading {args.eval_samples} test samples")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=cfg.get("eval_dataset_split", "test_sft"))
    if args.eval_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(args.eval_samples))

    results = []
    for i, sample in enumerate(ds):
        if i % 100 == 0:
            print(f"  [{i}/{len(ds)}]")
        loss = compute_sample_loss(
            model, tokenizer, sample["messages"], cfg["max_seq_length"], device
        )
        results.append({"loss": loss, "messages": sample["messages"]})

    results.sort(key=lambda x: x["loss"], reverse=True)
    n_hard = max(1, int(len(results) * args.top_ratio))
    hard = results[:n_hard]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        for item in hard:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[find_hard] Wrote {n_hard} hard samples (top {args.top_ratio*100:.0f}% by loss) to {args.output}")
    print(f"  Loss range: {hard[-1]['loss']:.4f} ~ {hard[0]['loss']:.4f}")


if __name__ == "__main__":
    main()
