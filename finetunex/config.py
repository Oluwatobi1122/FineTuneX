"""
Pydantic-powered configuration system for FineTuneX.
All configs are type-validated at construction time, catching errors before training starts.
"""

from __future__ import annotations

import yaml
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class QuantizationType(str, Enum):
    NF4 = "nf4"
    FP4 = "fp4"


class DataFormat(str, Enum):
    INSTRUCTION = "instruction"
    CONVERSATION = "conversation"
    PLAIN_TEXT = "plain_text"
    CUSTOM = "custom"


class LRScheduler(str, Enum):
    LINEAR = "linear"
    COSINE = "cosine"
    COSINE_WITH_RESTARTS = "cosine_with_restarts"
    POLYNOMIAL = "polynomial"
    CONSTANT = "constant"
    CONSTANT_WITH_WARMUP = "constant_with_warmup"


class ModelConfig(BaseModel):
    name_or_path: str = Field(..., description="HuggingFace model ID or local path")
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: QuantizationType = QuantizationType.NF4
    bnb_4bit_use_double_quant: bool = True
    use_flash_attention_2: bool = False
    trust_remote_code: bool = False
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = None

    @model_validator(mode="after")
    def validate_quantization(self) -> "ModelConfig":
        if self.load_in_4bit and self.load_in_8bit:
            raise ValueError("Cannot set both load_in_4bit and load_in_8bit.")
        return self


class LoRAConfig(BaseModel):
    enabled: bool = True
    r: int = Field(16, ge=1, description="LoRA rank")
    alpha: int = Field(32, ge=1, description="LoRA scaling alpha")
    dropout: float = Field(0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"
    modules_to_save: Optional[list[str]] = None
    use_dora: bool = False  # Weight-decomposed LoRA (DoRA)
    use_rslora: bool = False  # Rank-stabilized LoRA

    @field_validator("r")
    @classmethod
    def r_must_be_power_of_two(cls, v: int) -> int:
        if v & (v - 1) != 0:
            import warnings
            warnings.warn(f"LoRA rank r={v} is not a power of 2. This may affect performance.")
        return v


class DataConfig(BaseModel):
    train_path: str = Field(..., description="Path to training JSONL file or HF dataset name")
    eval_path: Optional[str] = None
    max_seq_length: int = Field(2048, ge=64, le=131072)
    format: DataFormat = DataFormat.INSTRUCTION
    instruction_template: str = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
    response_template: str = "### Response:\n"
    num_workers: int = 4
    shuffle: bool = True
    seed: int = 42
    train_on_inputs: bool = False  # If False, mask out instruction tokens in loss
    dataset_name: Optional[str] = None  # HuggingFace dataset name
    dataset_config: Optional[str] = None
    text_field: str = "text"
    max_samples: Optional[int] = None  # Limit training samples (useful for debugging)

    @field_validator("train_path")
    @classmethod
    def validate_train_path(cls, v: str) -> str:
        p = Path(v)
        if p.suffix in (".jsonl", ".json", ".csv", ".parquet") and not p.exists():
            raise ValueError(f"Training file not found: {v}")
        return v


class TrainingArguments(BaseModel):
    output_dir: str = "outputs/run"
    num_epochs: int = Field(3, ge=1)
    per_device_train_batch_size: int = Field(4, ge=1)
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = Field(4, ge=1)
    learning_rate: float = Field(2e-4, gt=0)
    lr_scheduler: LRScheduler = LRScheduler.COSINE
    warmup_ratio: float = Field(0.03, ge=0.0, le=1.0)
    weight_decay: float = 0.001
    max_grad_norm: float = 1.0
    fp16: bool = False
    bf16: bool = True
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 10
    eval_strategy: Literal["steps", "epoch", "no"] = "steps"
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    report_to: list[str] = ["wandb"]
    remove_unused_columns: bool = False
    group_by_length: bool = True  # Dynamic padding for efficiency
    dataloader_pin_memory: bool = True
    max_steps: int = -1  # Override num_epochs if > 0
    neftune_noise_alpha: Optional[float] = None  # NEFTune noise for better instruction tuning

    @model_validator(mode="after")
    def validate_precision(self) -> "TrainingArguments":
        if self.fp16 and self.bf16:
            raise ValueError("Cannot use both fp16 and bf16.")
        return self


class WandbConfig(BaseModel):
    enabled: bool = False
    project: str = "finetunex"
    run_name: Optional[str] = None
    tags: list[str] = []
    notes: str = ""
    entity: Optional[str] = None


class EvalConfig(BaseModel):
    enabled: bool = True
    metrics: list[str] = ["loss", "perplexity"]
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
    num_beams: int = 1


class TrainingConfig(BaseModel):
    """Root configuration object. Load from YAML or construct directly."""

    model: ModelConfig
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    data: DataConfig
    training: TrainingArguments
    wandb: WandbConfig = Field(default_factory=WandbConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    seed: int = 42
    debug: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainingConfig":
        """Load and validate config from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r") as f:
            data: dict[str, Any] = yaml.safe_load(f)
        return cls(**data)

    def to_yaml(self, path: str | Path) -> None:
        """Serialize config to YAML."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)

    def effective_batch_size(self) -> int:
        """Total effective batch size across all GPUs and gradient accumulation."""
        import torch
        n_gpus = max(1, torch.cuda.device_count())
        return (
            self.training.per_device_train_batch_size
            * self.training.gradient_accumulation_steps
            * n_gpus
        )

    def summary(self) -> str:
        """Return a human-readable config summary."""
        lines = [
            "─" * 50,
            f"  Model:      {self.model.name_or_path}",
            f"  Quant:      {'4-bit' if self.model.load_in_4bit else '8-bit' if self.model.load_in_8bit else 'none'}",
            f"  LoRA:       r={self.lora.r}, α={self.lora.alpha}",
            f"  Train data: {self.data.train_path}",
            f"  Epochs:     {self.training.num_epochs}",
            f"  Eff. batch: {self.effective_batch_size()}",
            f"  LR:         {self.training.learning_rate}",
            f"  Output:     {self.training.output_dir}",
            "─" * 50,
        ]
        return "\n".join(lines)
