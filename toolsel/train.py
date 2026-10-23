"""LoRA SFT of Qwen3.5-0.8B on tool-selection examples.

Loss is on the completion only (the native <tool_call> block + <|im_end|>); the prompt is
the chat template with the candidate tools (see toolsel.format).

  python -m toolsel.train --config configs/train_lora.yaml [--train FILE] [--max-train N]
         [--run-name NAME] [--output-root DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import yaml
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, Trainer,
                          TrainerCallback, TrainingArguments)

from toolsel.data.pipeline import example_calls
from toolsel.format import render_example


def load_examples(path, limit=None, seed=0):
    """path: a jsonl file, a list of them, or a comma-separated string (rows concatenated)."""
    paths = path.split(",") if isinstance(path, str) else path
    rows = [json.loads(l) for p in paths for l in open(p) if l.strip()]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, rows, tokenizer, max_len):
        self.items, self.n_truncated = [], 0
        for r in rows:
            prompt, completion = render_example(tokenizer, r["query"], r["tools"], example_calls(r),
                                                response=r.get("response"))
            p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            c = tokenizer(completion, add_special_tokens=False)["input_ids"]
            if len(p) + len(c) > max_len:
                self.n_truncated += 1
                continue
            self.items.append({"input_ids": p + c, "labels": [-100] * len(p) + c})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(pad_id):
    def fn(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        labels = torch.full((len(batch), n), -100)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}
    return fn


class CSVLogger(TrainerCallback):
    def __init__(self, path):
        self.path = path
        self.f = open(path, "w")
        self.f.write("step,epoch,loss,eval_loss,learning_rate,grad_norm\n")

    def on_log(self, args, state, control, logs=None, **kw):
        logs = logs or {}
        if "loss" in logs or "eval_loss" in logs:
            self.f.write(f"{state.global_step},{logs.get('epoch', state.epoch)},{logs.get('loss', '')},"
                         f"{logs.get('eval_loss', '')},{logs.get('learning_rate', '')},"
                         f"{logs.get('grad_norm', '')}\n")
            self.f.flush()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train")
    ap.add_argument("--val")
    ap.add_argument("--max-train", type=int)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--run-name")
    ap.add_argument("--output-root")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config key, value parsed as YAML (e.g. --set lora_r=32)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for k in ["train", "val", "max_train", "epochs", "run_name", "output_root"]:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise SystemExit(f"--set: unknown config key {k}")
        v = yaml.safe_load(v)
        if isinstance(v, str):  # YAML 1.1 reads "1e-4" (no dot) as a string
            try:
                v = float(v)
            except ValueError:
                pass
        cfg[k] = v
    run_name = cfg.get("run_name") or time.strftime("lora-%Y%m%d-%H%M%S")
    out = Path(os.path.expandvars(cfg["output_root"])) / run_name
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    train_rows = load_examples(cfg["train"], cfg.get("max_train"), cfg["seed"])
    val_rows = load_examples(cfg["val"], cfg.get("max_val_loss"), cfg["seed"]) if cfg.get("val") else []
    train_ds = SFTDataset(train_rows, tok, cfg["max_len"])
    val_ds = SFTDataset(val_rows, tok, cfg["max_len"]) if val_rows else None
    print(f"train {len(train_ds)} (truncated {train_ds.n_truncated}), "
          f"val {len(val_ds) if val_ds else 0}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], dtype=torch.bfloat16)
    model.config.use_cache = False
    lora = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules=cfg["lora_target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"trainable params {trainable:,} / {total:,}", flush=True)

    targs = TrainingArguments(
        output_dir=str(out / "trainer"), run_name=run_name,
        num_train_epochs=cfg["epochs"], learning_rate=cfg["lr"], lr_scheduler_type="cosine",
        warmup_steps=cfg["warmup_ratio"], weight_decay=0.0,  # float < 1 = fraction of steps (tf 5.x)
        per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], bf16=True,
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        logging_steps=cfg["logging_steps"], eval_strategy="epoch" if val_ds else "no",
        save_strategy="no", report_to=[], seed=cfg["seed"], dataloader_num_workers=1,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate(tok.pad_token_id or tok.eos_token_id),
                      callbacks=[CSVLogger(out / "train_log.csv")])
    t0 = time.time()
    result = trainer.train()
    train_seconds = time.time() - t0

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    if cfg.get("save_merged", True):
        merged = model.merge_and_unload()
        merged.save_pretrained(out / "merged")
        # full processor (tokenizer + vision preprocessor configs) so vLLM loads it like the base
        AutoProcessor.from_pretrained(cfg["model"]).save_pretrained(out / "merged")

    metrics = {"train_loss": result.training_loss, "train_seconds": round(train_seconds, 1),
               "train_examples": len(train_ds), "steps": result.global_step,
               "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "trainable_params": trainable}
    if val_ds:
        metrics.update({k: v for k, v in trainer.evaluate().items()})
    json.dump(metrics, open(out / "train_metrics.json", "w"), indent=2)
    json.dump({**cfg, "run_name": run_name, "git_commit": git_commit(),
               "gpu": torch.cuda.get_device_name(0)},
              open(out / "config.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
