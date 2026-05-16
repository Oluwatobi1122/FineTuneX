"""
FineTuneX CLI — `finetunex train|eval|export`
"""

from __future__ import annotations

import argparse
import sys


def cmd_train(args: argparse.Namespace) -> None:
    from finetunex.config import TrainingConfig
    from finetunex.trainers.sft_trainer import SFTTrainer

    config = TrainingConfig.from_yaml(args.config)
    if args.output_dir:
        config.training.output_dir = args.output_dir
    if args.epochs:
        config.training.num_epochs = args.epochs

    trainer = SFTTrainer(config)
    trainer.train()


def cmd_eval(args: argparse.Namespace) -> None:
    from finetunex.config import TrainingConfig
    from finetunex.utils.metrics import evaluate_checkpoint, format_metrics

    config = TrainingConfig.from_yaml(args.config)
    metrics = evaluate_checkpoint(args.checkpoint, config)
    print(format_metrics(metrics))


def cmd_export(args: argparse.Namespace) -> None:
    from finetunex.utils.logging import get_logger
    logger = get_logger(__name__)

    if args.format == "gguf":
        logger.info("GGUF export requires llama.cpp. See docs/export.md for instructions.")
    elif args.format == "onnx":
        logger.info("Exporting to ONNX...")
        # ONNX export implementation
    elif args.format == "merged":
        logger.info(f"Merging LoRA adapter into base model at '{args.checkpoint}'...")
        from peft import AutoPeftModelForCausalLM
        from transformers import AutoTokenizer
        model = AutoPeftModelForCausalLM.from_pretrained(args.checkpoint)
        merged = model.merge_and_unload()
        out = args.output or args.checkpoint + "-merged"
        merged.save_pretrained(out)
        AutoTokenizer.from_pretrained(args.checkpoint).save_pretrained(out)
        logger.info(f"Merged model saved to '{out}'")
    else:
        raise ValueError(f"Unknown format: {args.format}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="finetunex",
        description="FineTuneX — Fine-tuning framework for LLMs",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Run fine-tuning")
    p_train.add_argument("--config", required=True, help="Path to YAML config")
    p_train.add_argument("--output-dir", default=None, help="Override output directory")
    p_train.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    p_train.set_defaults(func=cmd_train)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate a checkpoint")
    p_eval.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    p_eval.add_argument("--config", required=True, help="Path to YAML config")
    p_eval.set_defaults(func=cmd_eval)

    # export
    p_export = sub.add_parser("export", help="Export model to different formats")
    p_export.add_argument("--checkpoint", required=True)
    p_export.add_argument("--format", choices=["gguf", "onnx", "merged"], default="merged")
    p_export.add_argument("--output", default=None)
    p_export.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
