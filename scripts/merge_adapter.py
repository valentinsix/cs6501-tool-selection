"""Merge a LoRA adapter into the base model, for runs uploaded without merged weights.

  python scripts/merge_adapter.py checkpoints/v1-r32-e2/adapter checkpoints/v1-r32-e2/merged

The output loads like any training run's merged/ folder (vLLM, eval_bfcl, eval_internal).
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("adapter")
ap.add_argument("out")
ap.add_argument("--base", default="Qwen/Qwen3.5-0.8B")
a = ap.parse_args()
base = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
PeftModel.from_pretrained(base, a.adapter).merge_and_unload().save_pretrained(a.out)
AutoProcessor.from_pretrained(a.base).save_pretrained(a.out)
print("merged ->", a.out)
