"""Unit tests for the TrainingConfig system."""

from __future__ import annotations

import pytest
import yaml
import tempfile
from pathlib import Path

from finetunex.config import (
    DataConfig,
    DataFormat,
    LoRAConfig,
    ModelConfig,
    TrainingArguments,
    TrainingConfig,
)


# ──────────────────────────────────────────────
#  Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def minimal_config(tmp_path):
    """A minimal valid TrainingConfig with a dummy train file."""
    train_file = tmp_path / "train.jsonl"
    train_file.write_text('{"instruction": "hello", "input": "", "output": "world"}\n')

    return TrainingConfig(
        model=ModelConfig(name_or_path="gpt2"),
        data=DataConfig(train_path=str(train_file)),
        training=TrainingArguments(output_dir=str(tmp_path / "output")),
    )


# ──────────────────────────────────────────────
#  ModelConfig
# ──────────────────────────────────────────────

def test_model_config_defaults():
    cfg = ModelConfig(name_or_path="gpt2")
    assert cfg.load_in_4bit is False
    assert cfg.load_in_8bit is False
    assert cfg.torch_dtype == "bfloat16"


def test_model_config_cant_use_4bit_and_8bit():
    with pytest.raises(ValueError, match="Cannot set both"):
        ModelConfig(name_or_path="gpt2", load_in_4bit=True, load_in_8bit=True)


# ──────────────────────────────────────────────
#  LoRAConfig
# ──────────────────────────────────────────────

def test_lora_config_defaults():
    cfg = LoRAConfig()
    assert cfg.r == 16
    assert cfg.alpha == 32
    assert "q_proj" in cfg.target_modules


def test_lora_config_non_power_of_two_warns():
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        LoRAConfig(r=12)
        assert any("power of 2" in str(warning.message) for warning in w)


# ──────────────────────────────────────────────
#  TrainingArguments
# ──────────────────────────────────────────────

def test_training_args_cant_use_fp16_and_bf16():
    with pytest.raises(ValueError, match="Cannot use both"):
        TrainingArguments(output_dir="out", fp16=True, bf16=True)


# ──────────────────────────────────────────────
#  TrainingConfig
# ──────────────────────────────────────────────

def test_effective_batch_size(minimal_config):
    cfg = minimal_config
    cfg.training.per_device_train_batch_size = 4
    cfg.training.gradient_accumulation_steps = 4
    # On a machine with no CUDA, n_gpus = 1
    result = cfg.effective_batch_size()
    assert result == 4 * 4 * 1


def test_summary_contains_model_name(minimal_config):
    summary = minimal_config.summary()
    assert "gpt2" in summary


def test_to_yaml_and_from_yaml_roundtrip(tmp_path, minimal_config):
    yaml_path = tmp_path / "config.yaml"
    minimal_config.to_yaml(yaml_path)
    assert yaml_path.exists()

    loaded = TrainingConfig.from_yaml(yaml_path)
    assert loaded.model.name_or_path == minimal_config.model.name_or_path
    assert loaded.lora.r == minimal_config.lora.r
    assert loaded.training.learning_rate == minimal_config.training.learning_rate


def test_from_yaml_raises_on_missing_file():
    with pytest.raises(FileNotFoundError):
        TrainingConfig.from_yaml("/nonexistent/path/config.yaml")


# ──────────────────────────────────────────────
#  DataConfig
# ──────────────────────────────────────────────

def test_data_config_raises_on_missing_file():
    with pytest.raises(ValueError, match="not found"):
        DataConfig(train_path="/nonexistent/train.jsonl")


def test_data_config_hf_dataset_name_doesnt_check_path():
    # HF dataset names don't map to local files — should not raise
    cfg = DataConfig(
        train_path="dummy_name",
        dataset_name="tatsu-lab/alpaca",
    )
    assert cfg.dataset_name == "tatsu-lab/alpaca"
