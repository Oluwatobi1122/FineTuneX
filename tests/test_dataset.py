"""Unit tests for dataset loading and preprocessing."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from finetunex.data.dataset import (
    format_conversation_example,
    format_instruction_example,
    ALPACA_TEMPLATE,
    DataCollatorForCausalLM,
)


def test_format_instruction_with_input():
    example = {
        "instruction": "Translate to French.",
        "input": "Hello, world!",
        "output": "Bonjour, monde!",
    }
    result = format_instruction_example(example, ALPACA_TEMPLATE)
    assert "Translate to French." in result
    assert "Hello, world!" in result
    assert "Bonjour, monde!" in result


def test_format_instruction_without_input():
    example = {
        "instruction": "Write a haiku about autumn.",
        "input": "",
        "output": "Leaves fall gently down...",
    }
    result = format_instruction_example(example, ALPACA_TEMPLATE)
    assert "Write a haiku about autumn." in result
    assert "### Input:" not in result
    assert "Leaves fall gently down..." in result


def test_format_conversation_basic():
    example = {
        "conversations": [
            {"from": "human", "value": "What is 2+2?"},
            {"from": "gpt", "value": "4."},
        ]
    }
    result = format_conversation_example(example)
    assert "### Human:" in result
    assert "What is 2+2?" in result
    assert "### Assistant:" in result
    assert "4." in result


def test_format_conversation_multi_turn():
    example = {
        "conversations": [
            {"from": "human", "value": "Tell me a joke."},
            {"from": "gpt", "value": "Why did the chicken cross the road?"},
            {"from": "human", "value": "Why?"},
            {"from": "gpt", "value": "To get to the other side!"},
        ]
    }
    result = format_conversation_example(example)
    assert result.count("### Human:") == 2
    assert result.count("### Assistant:") == 2


def test_data_collator_pads_to_longest(tmp_path):
    """DataCollatorForCausalLM should pad shorter sequences to match the longest."""
    from unittest.mock import MagicMock
    import torch

    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0

    collator = DataCollatorForCausalLM(tokenizer, max_seq_length=512)
    instances = [
        {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
        {"input_ids": [1, 2, 3, 4, 5], "labels": [1, 2, 3, 4, 5]},
    ]
    batch = collator(instances)

    assert batch["input_ids"].shape == (2, 5)
    assert batch["labels"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)
    # Shorter sequence should be padded with 0
    assert batch["input_ids"][0, 3].item() == 0
    assert batch["input_ids"][0, 4].item() == 0
