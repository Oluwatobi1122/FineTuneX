"""
Model loading, quantization configuration, and LoRA injection.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from finetunex.config import LoRAConfig, ModelConfig
from finetunex.utils.logging import get_logger

logger = get_logger(__name__)


def build_bnb_config(cfg: ModelConfig) -> Optional[BitsAndBytesConfig]:
    """Build a BitsAndBytes quantization config from ModelConfig."""
    if cfg.load_in_4bit:
        logger.info("Using 4-bit quantization (QLoRA mode)")
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
            bnb_4bit_quant_type=cfg.bnb_4bit_quant_type.value,
            bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        )
    elif cfg.load_in_8bit:
        logger.info("Using 8-bit quantization")
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_tokenizer(cfg: ModelConfig) -> PreTrainedTokenizerBase:
    """Load and configure tokenizer with sensible defaults."""
    logger.info(f"Loading tokenizer from '{cfg.name_or_path}'")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.name_or_path,
        trust_remote_code=cfg.trust_remote_code,
        use_fast=True,
    )
    # Ensure a pad token exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        logger.warning("Tokenizer has no pad_token. Using eos_token as pad_token.")

    # Right-padding for causal LM (avoids loss on padding)
    tokenizer.padding_side = "right"
    return tokenizer


def load_base_model(cfg: ModelConfig) -> PreTrainedModel:
    """Load the base causal LM with optional quantization and Flash Attention."""
    bnb_config = build_bnb_config(cfg)

    kwargs: dict = {
        "pretrained_model_name_or_path": cfg.name_or_path,
        "trust_remote_code": cfg.trust_remote_code,
        "torch_dtype": getattr(torch, cfg.torch_dtype),
        "device_map": "auto",
    }

    if bnb_config is not None:
        kwargs["quantization_config"] = bnb_config

    if cfg.use_flash_attention_2:
        kwargs["attn_implementation"] = "flash_attention_2"
        logger.info("Flash Attention 2 enabled")
    elif cfg.attn_implementation:
        kwargs["attn_implementation"] = cfg.attn_implementation

    logger.info(f"Loading model '{cfg.name_or_path}' ...")
    model = AutoModelForCausalLM.from_pretrained(**kwargs)
    model.config.use_cache = False  # Required for gradient checkpointing

    if cfg.load_in_4bit or cfg.load_in_8bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True
        )

    _log_model_params(model)
    return model


def inject_lora(model: PreTrainedModel, lora_cfg: LoRAConfig) -> PreTrainedModel:
    """Wrap model with LoRA adapters using PEFT."""
    if not lora_cfg.enabled:
        logger.info("LoRA disabled — performing full fine-tuning")
        return model

    peft_config = LoraConfig(
        r=lora_cfg.r,
        lora_alpha=lora_cfg.alpha,
        lora_dropout=lora_cfg.dropout,
        target_modules=lora_cfg.target_modules,
        bias=lora_cfg.bias,
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=lora_cfg.modules_to_save,
        use_dora=lora_cfg.use_dora,
        use_rslora=lora_cfg.use_rslora,
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def load_model_and_tokenizer(
    model_cfg: ModelConfig,
    lora_cfg: LoRAConfig,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Convenience function: load base model + tokenizer, inject LoRA."""
    tokenizer = load_tokenizer(model_cfg)
    model = load_base_model(model_cfg)
    model = inject_lora(model, lora_cfg)
    return model, tokenizer


def _log_model_params(model: PreTrainedModel) -> None:
    """Log total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"Model parameters: {total / 1e9:.2f}B total, "
        f"{trainable / 1e6:.1f}M trainable ({100 * trainable / total:.2f}%)"
    )
