#!/usr/bin/env python3
"""
scripts/merge_lora.py

Merge a LoRA adapter into the base model weights, producing a single
self-contained model that can be deployed without PEFT.

Usage:
    python scripts/merge_lora.py \
        --adapter outputs/llama3-qlora/final \
        --output outputs/llama3-merged \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def merge(adapter_path: str, output_path: str, dtype: str = "bfloat16") -> None:
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    torch_dtype = dtype_map.get(dtype, torch.bfloat16)

    print(f"Loading adapter from '{adapter_path}' ...")
    model = AutoPeftModelForCausalLM.from_pretrained(
        adapter_path,
        torch_dtype=torch_dtype,
        device_map="cpu",
    )

    print("Merging LoRA weights into base model ...")
    merged_model = model.merge_and_unload()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Saving merged model to '{out}' ...")
    merged_model.save_pretrained(str(out), safe_serialization=True)

    print("Saving tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    tokenizer.save_pretrained(str(out))

    # Compute and print param count
    total = sum(p.numel() for p in merged_model.parameters())
    print(f"\n✅ Merge complete!")
    print(f"   Parameters : {total / 1e9:.2f}B")
    print(f"   Output path: {out}")
    print(f"\nYou can now load the merged model with:")
    print(f"  from transformers import AutoModelForCausalLM")
    print(f"  model = AutoModelForCausalLM.from_pretrained('{out}')")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--adapter", required=True, help="Path to PEFT adapter checkpoint")
    parser.add_argument("--output", required=True, help="Output directory for merged model")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()
    merge(args.adapter, args.output, args.dtype)


if __name__ == "__main__":
    main()
