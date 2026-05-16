"""
Dataset loading, preprocessing, and tokenization pipeline.
Supports instruction, conversation, and plain-text formats.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase

from finetunex.config import DataConfig, DataFormat
from finetunex.utils.logging import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
#  Template rendering
# ──────────────────────────────────────────────

ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task"
    "{input_section}. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "{input_part}"
    "### Response:\n"
)


def format_instruction_example(example: Dict[str, Any], template: str) -> str:
    """Render a single instruction/input/output example into a prompt string."""
    instruction = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    output = example.get("output", "").strip()

    if inp:
        prompt = template.format(
            input_section=", using the input below as additional context",
            instruction=instruction,
            input_part=f"### Input:\n{inp}\n\n",
        )
    else:
        prompt = template.format(
            input_section="",
            instruction=instruction,
            input_part="",
        )
    return prompt + output


def format_conversation_example(example: Dict[str, Any]) -> str:
    """Render a ShareGPT-style conversation into a single string."""
    turns: List[Dict[str, str]] = example.get("conversations", [])
    parts = []
    for turn in turns:
        role = turn.get("from", "human")
        content = turn.get("value", "").strip()
        if role in ("human", "user"):
            parts.append(f"### Human:\n{content}")
        else:
            parts.append(f"### Assistant:\n{content}")
    return "\n\n".join(parts)


# ──────────────────────────────────────────────
#  Dataset builders
# ──────────────────────────────────────────────

def load_raw_dataset(cfg: DataConfig) -> DatasetDict:
    """Load raw data from JSONL file or HuggingFace Hub."""
    train_path = Path(cfg.train_path)

    if cfg.dataset_name:
        logger.info(f"Loading HF dataset '{cfg.dataset_name}' (config={cfg.dataset_config})")
        ds = load_dataset(cfg.dataset_name, cfg.dataset_config)
    elif train_path.suffix in (".jsonl", ".json"):
        logger.info(f"Loading local JSONL from '{train_path}'")
        files: Dict[str, Any] = {"train": str(train_path)}
        if cfg.eval_path:
            files["validation"] = cfg.eval_path
        ds = load_dataset("json", data_files=files)
    elif train_path.suffix in (".csv",):
        files = {"train": str(train_path)}
        if cfg.eval_path:
            files["validation"] = cfg.eval_path
        ds = load_dataset("csv", data_files=files)
    else:
        raise ValueError(f"Unsupported dataset format: {train_path.suffix}")

    if cfg.max_samples and cfg.max_samples > 0:
        logger.info(f"Limiting to {cfg.max_samples} training samples")
        ds["train"] = ds["train"].select(range(min(cfg.max_samples, len(ds["train"]))))

    return ds


def build_formatting_func(cfg: DataConfig) -> Callable[[Dict[str, Any]], str]:
    """Return a function that converts a raw example dict into a prompt string."""
    if cfg.format == DataFormat.INSTRUCTION:
        def fmt(example: Dict[str, Any]) -> str:
            return format_instruction_example(example, ALPACA_TEMPLATE)
    elif cfg.format == DataFormat.CONVERSATION:
        def fmt(example: Dict[str, Any]) -> str:
            return format_conversation_example(example)
    elif cfg.format == DataFormat.PLAIN_TEXT:
        def fmt(example: Dict[str, Any]) -> str:
            return example.get(cfg.text_field, "")
    else:
        raise ValueError(f"Unknown format: {cfg.format}")
    return fmt


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    cfg: DataConfig,
    formatting_func: Callable[[Dict[str, Any]], str],
    train_on_inputs: bool = False,
) -> Dataset:
    """Tokenize the dataset, optionally masking input tokens from the loss."""

    def tokenize_fn(examples: Dict[str, List]) -> Dict[str, Any]:
        texts = [formatting_func({k: examples[k][i] for k in examples}) for i in range(len(next(iter(examples.values()))))]

        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=cfg.max_seq_length,
            padding=False,
            return_tensors=None,
        )

        if not train_on_inputs:
            # Mask all tokens except the response part
            labels = []
            for ids in tokenized["input_ids"]:
                lbl = list(ids)
                # Find response boundary using response template
                resp_ids = tokenizer.encode(
                    cfg.response_template, add_special_tokens=False
                )
                for i in range(len(lbl) - len(resp_ids)):
                    if lbl[i : i + len(resp_ids)] == resp_ids:
                        lbl[:i + len(resp_ids)] = [-100] * (i + len(resp_ids))
                        break
                labels.append(lbl)
            tokenized["labels"] = labels
        else:
            tokenized["labels"] = [list(ids) for ids in tokenized["input_ids"]]

        return tokenized

    logger.info("Tokenizing dataset...")
    tokenized = dataset.map(
        tokenize_fn,
        batched=True,
        num_proc=cfg.num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )

    original_len = len(dataset)
    # Filter out sequences that are entirely masked
    tokenized = tokenized.filter(
        lambda x: any(l != -100 for l in x["labels"]),
        desc="Filtering empty labels",
    )
    if len(tokenized) < original_len:
        logger.warning(
            f"Filtered {original_len - len(tokenized)} examples with no valid labels."
        )
    return tokenized


class DataCollatorForCausalLM:
    """
    Dynamic padding collator for causal language modeling.
    Pads sequences to the longest in the batch.
    """

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_seq_length: int):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __call__(self, instances: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(inst["input_ids"], dtype=torch.long) for inst in instances]
        labels = [torch.tensor(inst["labels"], dtype=torch.long) for inst in instances]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )

        attention_mask = input_ids.ne(self.tokenizer.pad_token_id).long()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
