#!/usr/bin/env python3
"""
scripts/prepare_data.py

Prepare and validate datasets for FineTuneX training.
Converts various input formats to the standard JSONL format.

Usage:
    python scripts/prepare_data.py --input raw_data.csv --format alpaca --output data/train.jsonl
    python scripts/prepare_data.py --input sharegpt.json --format sharegpt --output data/train.jsonl --split 0.95
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, Generator, List


# ──────────────────────────────────────────────
#  Format converters
# ──────────────────────────────────────────────

def convert_alpaca(records: List[Dict]) -> Generator[Dict, None, None]:
    """Pass through Alpaca-format records (instruction / input / output)."""
    for rec in records:
        if not rec.get("instruction") or not rec.get("output"):
            continue
        yield {
            "instruction": rec["instruction"].strip(),
            "input": rec.get("input", "").strip(),
            "output": rec["output"].strip(),
        }


def convert_sharegpt(records: List[Dict]) -> Generator[Dict, None, None]:
    """Convert ShareGPT-style conversations."""
    for rec in records:
        turns = rec.get("conversations", [])
        if len(turns) < 2:
            continue
        yield {"conversations": turns}


def convert_oasst(records: List[Dict]) -> Generator[Dict, None, None]:
    """Convert OpenAssistant (OASST) export format."""
    for rec in records:
        if rec.get("role") != "prompter" or not rec.get("text"):
            continue
        yield {
            "instruction": rec["text"].strip(),
            "input": "",
            "output": rec.get("reply_to", ""),
        }


def convert_csv(path: Path, instruction_col: str, output_col: str, input_col: str = "") -> Generator[Dict, None, None]:
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get(instruction_col) or not row.get(output_col):
                continue
            yield {
                "instruction": row[instruction_col].strip(),
                "input": row.get(input_col, "").strip() if input_col else "",
                "output": row[output_col].strip(),
            }


# ──────────────────────────────────────────────
#  Validation
# ──────────────────────────────────────────────

def validate_record(record: Dict[str, Any], fmt: str) -> bool:
    if fmt in ("alpaca", "oasst"):
        return bool(record.get("instruction")) and bool(record.get("output"))
    if fmt == "sharegpt":
        return len(record.get("conversations", [])) >= 2
    return True


def compute_stats(records: List[Dict]) -> Dict[str, Any]:
    """Compute basic dataset statistics."""
    lengths = []
    for rec in records:
        text = " ".join([
            rec.get("instruction", ""),
            rec.get("input", ""),
            rec.get("output", ""),
        ])
        lengths.append(len(text.split()))

    import statistics
    return {
        "count": len(records),
        "avg_words": round(statistics.mean(lengths), 1) if lengths else 0,
        "median_words": round(statistics.median(lengths), 1) if lengths else 0,
        "max_words": max(lengths) if lengths else 0,
        "min_words": min(lengths) if lengths else 0,
    }


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets for FineTuneX")
    parser.add_argument("--input", required=True, help="Input file path")
    parser.add_argument("--format", choices=["alpaca", "sharegpt", "oasst", "csv"],
                        default="alpaca", help="Input format")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--split", type=float, default=0.0,
                        help="Train/eval split ratio (0 = no split, 0.95 = 95%% train)")
    parser.add_argument("--eval-output", default=None, help="Eval JSONL path (when --split > 0)")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle before writing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap total samples")
    # CSV-specific
    parser.add_argument("--instruction-col", default="instruction")
    parser.add_argument("--output-col", default="output")
    parser.add_argument("--input-col", default="")
    args = parser.parse_args()

    random.seed(args.seed)
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load
    print(f"Loading '{input_path}' (format={args.format}) ...")
    if args.format == "csv":
        records = list(convert_csv(input_path, args.instruction_col, args.output_col, args.input_col))
    else:
        with open(input_path, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raw = [raw]

        converter = {"alpaca": convert_alpaca, "sharegpt": convert_sharegpt, "oasst": convert_oasst}[args.format]
        records = list(converter(raw))

    # Validate
    records = [r for r in records if validate_record(r, args.format)]
    print(f"  Valid records: {len(records)}")

    if args.max_samples > 0:
        records = records[: args.max_samples]
        print(f"  Capped to {len(records)}")

    if args.shuffle:
        random.shuffle(records)

    # Stats
    stats = compute_stats(records)
    print(f"  Stats: {stats}")

    # Split
    if args.split > 0.0:
        n_train = int(len(records) * args.split)
        train_records = records[:n_train]
        eval_records = records[n_train:]
        eval_out = args.eval_output or str(output_path.parent / "eval.jsonl")
        with open(eval_out, "w", encoding="utf-8") as f:
            for rec in eval_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  Eval → {eval_out} ({len(eval_records)} records)")
    else:
        train_records = records

    # Write
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"  Train → {output_path} ({len(train_records)} records)")
    print("Done ✓")


if __name__ == "__main__":
    main()
