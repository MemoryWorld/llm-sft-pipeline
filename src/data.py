"""
Dataset loading and preprocessing for ultrachat_200k.
Format: each sample has a 'messages' list of {role, content} dicts.
"""

from datasets import load_dataset, Dataset
from transformers import PreTrainedTokenizer
from typing import Optional


def load_ultrachat(
    split: str,
    tokenizer: PreTrainedTokenizer,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    return ds


def load_hard_samples(path: str) -> Dataset:
    import json
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return Dataset.from_list(rows)


def format_chat(sample: dict, tokenizer: PreTrainedTokenizer) -> dict:
    """Apply chat template and return dict with 'text' key for SFTTrainer."""
    text = tokenizer.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}
