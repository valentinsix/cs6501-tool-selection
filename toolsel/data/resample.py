"""Distractor ablation: rebuild an existing train set with every toolset re-drawn as all-hard
(same-family siblings) or all-random (other domains). Queries, targets and n_tools are unchanged,
so the only difference between variants is the distractors.

  python -m toolsel.data.resample --src data/gen/v1 --modes hard random --out-prefix data/gen/v1

Distractors are drawn only from tools that already appear in the source train set (so they are
BFCL-decontaminated and disjoint from val families). A new toolset may make a query ambiguous,
so each variant is blind-solved again by the local teacher (configs teachers.local, free); only examples
kept in *every* variant are written, giving equal-size sets over identical examples:
<out-prefix>_<mode>/train.jsonl (+ val.jsonl copied from src, manifest.json), plus
<out-prefix>_orig with the same examples and their original toolsets as the baseline.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

from toolsel.data.pipeline import describe, log, pick_toolset, read_jsonl, stage_verify, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gen/v1")
    ap.add_argument("--config", default="configs/data_v1.yaml")
    ap.add_argument("--modes", nargs="+", default=["hard", "random"])
    ap.add_argument("--out-prefix", default="data/gen/v1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    src = Path(args.src)
    train = read_jsonl(src / "train.jsonl")
    allowed = {t["name"] for ex in train for t in ex["tools"]}
    families = []
    for fam in read_jsonl(src / "tools.jsonl"):
        fns = [f for f in fam["functions"] if f["name"] in allowed]
        if fns:
            families.append({**fam, "functions": fns})
    by_id = {f["family_id"]: f for f in families}
    by_domain = {}
    for f in families:
        by_domain.setdefault(f["domain"], []).append(f)

    spec = cfg["teachers"]["local"]
    from toolsel.data.teacher import Teacher
    teacher = Teacher(spec["model"], max_model_len=spec["max_model_len"],
                      gpu_memory_utilization=spec["gpu_memory_utilization"], seed=args.seed,
                      **spec.get("vllm_kwargs", {}))

    variants, stats = {}, {}
    for mode in args.modes:
        rng = random.Random(f"{args.seed}-resample-{mode}")
        rows, short = [], 0
        for ex in train:
            fam = by_id[ex["family_id"]]
            target = next(t for t in ex["tools"] if t["name"] == ex["target"]["name"])
            tools = pick_toolset(rng, fam, target, ex["n_tools"], mode, by_domain, families)
            short += len(tools) < ex["n_tools"]
            rows.append({**ex, "tools": tools, "n_tools": len(tools), "distractor_type": mode,
                         "resampled_from": str(src)})
        kept, st, _ = stage_verify(cfg, teacher, rows)
        st["short_toolsets"] = short
        variants[mode] = {e["id"]: e for e in kept}
        stats[mode] = st
        log(f"{mode}: {st}")

    common = set.intersection(*(set(v) for v in variants.values()))
    log(f"kept in all variants: {len(common)}/{len(train)}")
    # baseline on the same examples with their original (50/25/25 hard/mixed/random) toolsets
    variants["orig"] = {e["id"]: e for e in train}
    stats["orig"] = {}
    for mode, kept in variants.items():
        out = Path(f"{args.out_prefix}_{mode}")
        out.mkdir(parents=True, exist_ok=True)
        rows = [kept[e["id"]] for e in train if e["id"] in common]
        write_jsonl(out / "train.jsonl", rows)
        shutil.copy(src / "val.jsonl", out / "val.jsonl")
        json.dump({"src": str(src), "mode": mode, "verify": stats[mode], "n_common": len(common),
                   "train": describe(rows)}, open(out / "manifest.json", "w"), indent=2)


if __name__ == "__main__":
    main()
