"""
Evaluation metrics: perplexity, ROUGE, BERTScore, and custom task metrics.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import torch
import numpy as np


def compute_perplexity(losses: List[float]) -> float:
    """Compute perplexity from a list of cross-entropy losses."""
    avg_loss = np.mean(losses)
    return math.exp(avg_loss)


def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L scores."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = {"rouge1": [], "rouge2": [], "rougeL": []}
        for pred, ref in zip(predictions, references):
            result = scorer.score(ref, pred)
            for key in scores:
                scores[key].append(result[key].fmeasure)
        return {k: np.mean(v) for k, v in scores.items()}
    except ImportError:
        return {}


def compute_bleu(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute BLEU score using sacrebleu."""
    try:
        import sacrebleu
        result = sacrebleu.corpus_bleu(predictions, [references])
        return {"bleu": result.score}
    except ImportError:
        return {}


def evaluate_checkpoint(checkpoint_path: str, config: Any) -> Dict[str, float]:
    """
    Load a saved checkpoint and run the evaluation suite.
    Returns a dict of metric_name -> value.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    from finetunex.utils.logging import get_logger

    logger = get_logger(__name__)
    logger.info(f"Evaluating checkpoint: {checkpoint_path}")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    metrics: Dict[str, float] = {}

    # Perplexity on eval set
    if config.data.eval_path:
        import json
        from pathlib import Path

        eval_data = [json.loads(l) for l in open(config.data.eval_path)]
        losses = []
        with torch.no_grad():
            for example in eval_data[:200]:  # Cap at 200 for speed
                text = example.get("text") or example.get("output", "")
                if not text:
                    continue
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                out = model(**enc, labels=enc["input_ids"])
                losses.append(out.loss.item())

        if losses:
            metrics["eval_loss"] = float(np.mean(losses))
            metrics["perplexity"] = compute_perplexity(losses)
            logger.info(f"Eval loss: {metrics['eval_loss']:.4f} | PPL: {metrics['perplexity']:.2f}")

    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    """Pretty-print a metrics dict."""
    lines = ["─" * 40, "  Evaluation Results", "─" * 40]
    for k, v in metrics.items():
        lines.append(f"  {k:<25} {v:.4f}")
    lines.append("─" * 40)
    return "\n".join(lines)
