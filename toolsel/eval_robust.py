"""Robustness to extra candidate tools on BFCL Multiple / Live Multiple.

  python -m toolsel.eval_robust --model M --tag NAME [--k 4 8 16] [--kinds similar random]
         [--quantization fp8]

Each question keeps its BFCL functions and gets K extra functions drawn from the other BFCL
single-turn questions (multiple, live_multiple, simple_python, live_simple):

  similar — the K pool functions closest to the gold function(s) + query (TF-IDF cosine over
            name and description tokens): look-alike tools, the hard case.
  random  — K pool functions drawn at random.

Settings are nested (K=4 is a prefix of K=8 ...) and extras are inserted at random positions
while the original functions keep their order, so only the number and kind of extras change.
Pool functions that share a name (or last dotted segment) with a function in the question, or
whose text is close to a gold function (cosine >= --max-sim, default 0.5), are excluded: they could
be a valid alternative answer. Lexical similarity cannot catch every equivalent tool, so each
prediction also records picked_extra (it called an injected function) and the summary reports
the rate. Scoring = eval_bfcl.score (official AST checker). Writes
results/robust_<tag>_<kind><K>.json per setting (same layout as eval_bfcl's output).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import time
import zlib

from toolsel.eval_bfcl import CATEGORIES, load_category, score, split_question, summarize
from toolsel.format import render_prompt

CALLED = re.compile(r"<function=([^>\n]+)>")
POOL_CATEGORIES = ["multiple", "live_multiple", "simple_python", "live_simple"]


def tokens(text: str) -> list[str]:
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1]


def fn_text(f: dict) -> str:
    return f"{f['name']} {f['name']} {f.get('description', '')}"  # name counted twice


def short(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower()


class Pool:
    def __init__(self, bfcl_dir: str):
        seen, self.fns = set(), []
        for cat in POOL_CATEGORIES:
            for q, _ in load_category(bfcl_dir, cat):
                for f in q["function"]:
                    if f["name"] not in seen:
                        seen.add(f["name"])
                        self.fns.append(f)
        docs = [tokens(fn_text(f)) for f in self.fns]
        df = collections.Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(len(docs) / c) + 1 for t, c in df.items()}
        self.vecs = [self.vec(d) for d in docs]

    def vec(self, toks: list[str]) -> dict:
        tf = collections.Counter(toks)
        v = {t: c * self.idf.get(t, math.log(len(self.fns)) + 1) for t, c in tf.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / n for t, x in v.items()}

    @staticmethod
    def cos(a: dict, b: dict) -> float:
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(t, 0.0) for t, x in a.items())

    def extras(self, q: dict, gt, query: str, k: int, kind: str, max_sim: float, seed: int):
        names = {f["name"] for f in q["function"]}
        shorts = {short(n) for n in names}
        gold_names = {next(iter(g)) for g in gt}
        gold = [f for f in q["function"] if f["name"] in gold_names]
        gold_vecs = [self.vec(tokens(fn_text(f))) for f in gold]
        target = self.vec(tokens(" ".join(fn_text(f) for f in gold) + " " + query))
        cands = []
        for i, f in enumerate(self.fns):
            if f["name"] in names or short(f["name"]) in shorts:
                continue
            if any(self.cos(self.vecs[i], g) >= max_sim for g in gold_vecs):
                continue
            cands.append(i)
        if kind == "similar":
            cands.sort(key=lambda i: -self.cos(self.vecs[i], target))
            chosen = cands[:k]
        else:
            chosen = random.Random(seed).sample(cands, k)
        return [self.fns[i] for i in chosen]


def with_extras(functions: list[dict], extras: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = list(functions)
    for f in extras:
        out.insert(rng.randint(0, len(out)), f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="output name: results/robust_<tag>_<kind><K>.json")
    ap.add_argument("--k", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--kinds", nargs="+", default=["similar", "random"])
    ap.add_argument("--max-sim", type=float, default=0.5)
    ap.add_argument("--bfcl-dir", default="data/bfcl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--quantization")
    ap.add_argument("--max-num-seqs", type=int, default=256)  # 1024 exceeds Mamba cache on 4B/9B
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no model")
    args = ap.parse_args()

    pool = Pool(args.bfcl_dir)
    print(f"pool: {len(pool.fns)} functions", flush=True)
    kmax = max(args.k)
    data = {}  # cat -> [(q, gt, query, system, {kind: extras[kmax]})]
    for cat in CATEGORIES:
        rows = []
        for q, gt in load_category(args.bfcl_dir, cat)[:args.limit]:
            query, system = split_question(q)
            seed = zlib.crc32(q["id"].encode())
            ex = {kind: pool.extras(q, gt, query, kmax, kind, args.max_sim, seed)
                  for kind in args.kinds}
            rows.append((q, gt, query, system, ex))
        data[cat] = rows

    if args.dry_run:
        q, gt, query, system, ex = data["multiple"][0]
        print(query, "| gold:", [next(iter(g)) for g in gt])
        for kind in args.kinds:
            print(kind, [f["name"] for f in ex[kind]])
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=0,
              gpu_memory_utilization=args.gpu_memory_utilization, quantization=args.quantization,
              max_num_seqs=args.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=512)

    for kind in args.kinds:
        for k in args.k:
            summary = {"model": args.model, "extra_tools": k, "distractors": kind,
                       "max_sim": args.max_sim, "categories": {}}
            predictions = []
            for cat, rows in data.items():
                items, prompts = [], []
                for q, gt, query, system, ex in rows:
                    extra = ex[kind][:k]
                    fns = with_extras(q["function"], extra,
                                      zlib.crc32(f"{q['id']}/{kind}".encode()))
                    q2 = {**q, "function": fns}
                    items.append((q2, gt, [f["name"] for f in extra]))
                    prompts.append(render_prompt(tok, query, fns, system))
                t0 = time.time()
                outs = llm.generate(prompts, sp)
                res = []
                for (q2, gt, extra_names), o in zip(items, outs):
                    text = o.outputs[0].text
                    r = score(text, q2, gt, cat)
                    r["picked_extra"] = int(bool(set(CALLED.findall(text)) & set(extra_names)))
                    res.append(r)
                    predictions.append({"id": q2["id"], "category": cat,
                                        "n_functions": len(q2["function"]),
                                        "extra_names": extra_names,
                                        **r, "output": text})
                s = summarize(res)
                s["picked_extra"] = round(sum(r["picked_extra"] for r in res) / max(1, len(res)), 4)
                s["generate_seconds"] = round(time.time() - t0, 1)
                summary["categories"][cat] = s
                print(kind, k, cat, json.dumps(s), flush=True)
            cats = summary["categories"].values()
            summary["mean_accuracy"] = round(sum(c["accuracy"] for c in cats) / len(cats), 4)
            json.dump({**summary, "predictions": predictions},
                      open(f"results/robust_{args.tag}_{kind}{k}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
