"""
Supervised Fine-Tuning (SFT) Trainer.
Wraps HuggingFace TRL's SFTTrainer with FineTuneX config, rich logging,
automatic checkpointing, and evaluation hooks.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import torch
from transformers import TrainingArguments as HFTrainingArguments
from trl import SFTConfig, SFTTrainer as TRLSFTTrainer

from finetunex.config import TrainingConfig
from finetunex.data.dataset import (
    DataCollatorForCausalLM,
    build_formatting_func,
    load_raw_dataset,
    tokenize_dataset,
)
from finetunex.models.loader import load_model_and_tokenizer
from finetunex.utils.logging import get_logger, setup_rich_logging
from finetunex.utils.metrics import compute_perplexity

logger = get_logger(__name__)


class SFTTrainer:
    """
    High-level trainer for supervised fine-tuning.

    Usage:
        config = TrainingConfig.from_yaml("configs/llama3_qlora.yaml")
        trainer = SFTTrainer(config)
        trainer.train()
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        setup_rich_logging(debug=config.debug)
        self._set_seed(config.seed)

        if config.wandb.enabled:
            self._init_wandb()

        logger.info("Initializing FineTuneX SFTTrainer")
        logger.info(f"\n{config.summary()}")

    # ──────────────────────────────────────────────
    #  Public API
    # ──────────────────────────────────────────────

    def train(self) -> None:
        """Run the full training pipeline."""
        start = time.time()

        # 1. Load model + tokenizer
        model, tokenizer = load_model_and_tokenizer(
            self.config.model, self.config.lora
        )

        # 2. Load and preprocess dataset
        raw_ds = load_raw_dataset(self.config.data)
        fmt_fn = build_formatting_func(self.config.data)

        train_ds = tokenize_dataset(
            raw_ds["train"],
            tokenizer,
            self.config.data,
            fmt_fn,
            train_on_inputs=self.config.data.train_on_inputs,
        )
        eval_ds = None
        if "validation" in raw_ds:
            eval_ds = tokenize_dataset(
                raw_ds["validation"],
                tokenizer,
                self.config.data,
                fmt_fn,
                train_on_inputs=True,  # Full loss for eval
            )

        collator = DataCollatorForCausalLM(tokenizer, self.config.data.max_seq_length)

        # 3. Build HF TrainingArguments
        training_args = self._build_training_args()

        # 4. Build TRL SFTTrainer
        trainer = TRLSFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=collator,
        )

        # 5. Enable gradient checkpointing
        if self.config.training.gradient_checkpointing:
            model.enable_input_require_grads()

        # 6. Train!
        logger.info("🚀 Starting training...")
        trainer.train()

        # 7. Save final checkpoint
        output_dir = Path(self.config.training.output_dir) / "final"
        logger.info(f"Saving final model to '{output_dir}'")
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        elapsed = time.time() - start
        logger.info(f"✅ Training complete in {elapsed / 60:.1f} minutes.")
        logger.info(f"   Final checkpoint: {output_dir}")

    def evaluate(self, checkpoint_path: Optional[str] = None) -> dict:
        """Evaluate a checkpoint and return metrics."""
        from finetunex.utils.metrics import evaluate_checkpoint
        path = checkpoint_path or self.config.training.output_dir + "/final"
        return evaluate_checkpoint(path, self.config)

    # ──────────────────────────────────────────────
    #  Internals
    # ──────────────────────────────────────────────

    def _build_training_args(self) -> SFTConfig:
        t = self.config.training
        return SFTConfig(
            output_dir=t.output_dir,
            num_train_epochs=t.num_epochs,
            per_device_train_batch_size=t.per_device_train_batch_size,
            per_device_eval_batch_size=t.per_device_eval_batch_size,
            gradient_accumulation_steps=t.gradient_accumulation_steps,
            learning_rate=t.learning_rate,
            lr_scheduler_type=t.lr_scheduler.value,
            warmup_ratio=t.warmup_ratio,
            weight_decay=t.weight_decay,
            max_grad_norm=t.max_grad_norm,
            fp16=t.fp16,
            bf16=t.bf16,
            gradient_checkpointing=t.gradient_checkpointing,
            optim=t.optim,
            save_steps=t.save_steps,
            eval_steps=t.eval_steps,
            logging_steps=t.logging_steps,
            eval_strategy=t.eval_strategy,
            save_total_limit=t.save_total_limit,
            load_best_model_at_end=t.load_best_model_at_end,
            metric_for_best_model=t.metric_for_best_model,
            greater_is_better=t.greater_is_better,
            report_to=t.report_to if self.config.wandb.enabled else [],
            remove_unused_columns=t.remove_unused_columns,
            group_by_length=t.group_by_length,
            dataloader_num_workers=self.config.data.num_workers,
            dataloader_pin_memory=t.dataloader_pin_memory,
            max_steps=t.max_steps,
            neftune_noise_alpha=t.neftune_noise_alpha,
            seed=self.config.seed,
            max_seq_length=self.config.data.max_seq_length,
        )

    def _set_seed(self, seed: int) -> None:
        import random
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _init_wandb(self) -> None:
        try:
            import wandb
            w = self.config.wandb
            wandb.init(
                project=w.project,
                name=w.run_name,
                tags=w.tags,
                notes=w.notes,
                entity=w.entity,
                config=self.config.model_dump(),
            )
            logger.info(f"W&B run: {wandb.run.url}")
        except ImportError:
            logger.warning("wandb not installed. Skipping W&B logging.")
        except Exception as e:
            logger.warning(f"W&B init failed: {e}")
