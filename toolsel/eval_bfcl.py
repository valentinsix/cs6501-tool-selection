"""BFCL Multiple / Live Multiple evaluation with the official AST checker.

  python -m toolsel.eval_bfcl --model Qwen/Qwen3.5-0.8B --out results/bfcl_base.json \
         [--categories multiple live_multiple] [--limit N] [--quantization fp8]

Prompts are built exactly as in training (toolsel.format.render_prompt on the raw BFCL function
docs, thinking off, greedy decoding); outputs are decoded with to_bfcl(parse_tool_calls(...)) and
scored by bfcl_eval's ast_checker (pip package bfcl-eval==2026.3.23, data identical to our pinned
copy in data/bfcl). End-to-end accuracy = the official BFCL AST accuracy.

Extra metrics on top of the official one:
  tool  — exactly one call and its name equals the ground-truth function (tool selection)
  args  — official checker passes, among examples whose tool is correct (argument correctness)
  error — no_call | malformed | multiple_calls | wrong_tool | hallucinated_tool | missing_args | extra_args
          | wrong_type | wrong_values  (first failure, in that order)
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
import types

from toolsel.format import ParseError, parse_tool_calls, render_prompt, to_bfcl

# ast_checker imports bfcl_eval.constants.model_config only to look up whether a model's API
# rewrites "." to "_" in function names; that module drags in every API client. We keep dotted
# names verbatim, so stub it with underscore_to_dot=False.
_stub = types.ModuleType("bfcl_eval.constants.model_config")
_stub.MODEL_CONFIG_MAPPING = collections.defaultdict(
    lambda: types.SimpleNamespace(underscore_to_dot=False))
sys.modules.setdefault(_stub.__name__, _stub)

from bfcl_eval.constants.enums import Language  # noqa: E402
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker  # noqa: E402

CATEGORIES = ["multiple", "live_multiple"]


def load_category(bfcl_dir: str, cat: str):
    qs = [json.loads(l) for l in open(f"{bfcl_dir}/BFCL_v4_{cat}.json")]
    ans = {a["id"]: a["ground_truth"]
           for a in map(json.loads, open(f"{bfcl_dir}/possible_answer/BFCL_v4_{cat}.json"))}
    return [(q, ans[q["id"]]) for q in qs]


def split_question(q: dict) -> tuple[str, str | None]:
    msgs = q["question"][0]
    system = "\n".join(m["content"] for m in msgs if m["role"] == "system") or None
    query = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    return query, system


def classify(err_type: str) -> str:
    if "missing_required" in err_type:
        return "missing_args"
    if "unexpected_param" in err_type:
        return "extra_args"
    if "type_error" in err_type:
        return "wrong_type"
    return "wrong_values"


def score(text: str, q: dict, gt: list, cat: str) -> dict:
    try:
        decoded = to_bfcl(parse_tool_calls(text, q["function"]))
    except (ParseError, ValueError, SyntaxError):
        err = "malformed" if "<tool_call>" in text else "no_call"  # no_call = answered in prose
        return {"valid": 0, "parsed": 0, "tool": 0, "error": err}
    gold_name = next(iter(gt[0]))
    names = [next(iter(d)) for d in decoded]
    tool_ok = int(len(names) == 1 and names[0] == gold_name)
    res = ast_checker(q["function"], decoded, gt, Language.PYTHON, cat, "local")
    out = {"valid": int(res["valid"]), "parsed": 1, "tool": tool_ok, "error": None}
    if not res["valid"]:
        if len(names) != 1:
            out["error"] = "multiple_calls"
        elif not tool_ok:
            known = {f["name"] for f in q["function"]}
            out["error"] = "wrong_tool" if names[0] in known else "hallucinated_tool"
        else:
            out["error"] = classify(res.get("error_type", ""))
        out["checker_error"] = res.get("error_type")
        out["checker_detail"] = res.get("error")
    return out


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    right_tool = [r for r in rows if r["tool"]]
    return {
        "n": n,
        "accuracy": round(sum(r["valid"] for r in rows) / max(1, n), 4),  # official BFCL AST
        "parsed": round(sum(r["parsed"] for r in rows) / max(1, n), 4),
        "tool": round(len(right_tool) / max(1, n), 4),
        "args_given_tool": round(sum(r["valid"] for r in right_tool) / max(1, len(right_tool)), 4),
        "errors": dict(collections.Counter(r["error"] for r in rows if r["error"]).most_common()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    ap.add_argument("--categories", nargs="+", default=CATEGORIES)
    ap.add_argument("--bfcl-dir", default="data/bfcl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--quantization")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=0,
              gpu_memory_utilization=args.gpu_memory_utilization, quantization=args.quantization,
              max_num_seqs=args.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()

    summary = {"model": args.model, "categories": {}}
    predictions = []
    for cat in args.categories:
        items = load_category(args.bfcl_dir, cat)[:args.limit]
        prompts = []
        for q, _ in items:
            query, system = split_question(q)
            prompts.append(render_prompt(tok, query, q["function"], system))
        t0 = time.time()
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512))
        gen_s = time.time() - t0
        rows = []
        for (q, gt), o in zip(items, outs):
            text = o.outputs[0].text
            r = score(text, q, gt, cat)
            rows.append(r)
            predictions.append({"id": q["id"], "category": cat, "n_functions": len(q["function"]),
                                **r, "output": text})
        s = summarize(rows)
        s["generate_seconds"] = round(gen_s, 1)
        summary["categories"][cat] = s
        print(cat, json.dumps(s), flush=True)

    # BFCL's leaderboard averages categories unweighted; also report the pooled number
    cats = summary["categories"].values()
    summary["mean_accuracy"] = round(sum(c["accuracy"] for c in cats) / len(cats), 4)
    by_nf = collections.defaultdict(list)
    for p in predictions:
        by_nf[min(p["n_functions"], 6)].append(p)
    summary["by_n_functions"] = {f"{k}{'+' if k == 6 else ''}": summarize(v)
                                 for k, v in sorted(by_nf.items())}
    print(json.dumps(summary, indent=2))
    if args.out:
        json.dump({**summary, "predictions": predictions}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
