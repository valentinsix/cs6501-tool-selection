"""BFCL Multiple / Live Multiple evaluation with the official AST checker.

  python -m toolsel.eval_bfcl --model Qwen/Qwen3.5-0.8B --out results/bfcl_base.json \
         [--categories multiple live_multiple] [--limit N] [--quantization fp8] [--logprobs]

Prompts are built exactly as in training (toolsel.format.render_prompt on the raw BFCL function
docs, thinking off, greedy decoding); outputs are decoded with to_bfcl(parse_tool_calls(...)) and
scored by bfcl_eval's ast_checker (pip package bfcl-eval==2026.3.23, data identical to our pinned
copy in data/bfcl). End-to-end accuracy = the official BFCL AST accuracy.

Extra metrics on top of the official one:
  tool  — called functions == ground-truth functions as a multiset (tool selection)
  args  — official checker passes, among examples whose tool is correct (argument correctness)
  error — no_call | malformed | multiple_calls | wrong_tool | hallucinated_tool | missing_args | extra_args
          | wrong_type | wrong_values  (first failure, in that order); wrong_call_count for
          parallel; called_tool for irrelevance

--logprobs adds per-prediction confidences from the generated tokens' log-probs (greedy output
is unchanged): lp_sum / lp_min over the whole output, and lp_name / lp_name_min over the
function-name tokens (text after "<function=" up to ">"), used by scripts/cascade.py.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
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
# transfer checks (--categories transfer): other single-turn AST categories, plus relevance
# detection — irrelevance: correct iff the model makes no call; live_relevance: iff it makes one.
TRANSFER = ["simple_python", "live_simple", "parallel", "parallel_multiple", "live_parallel",
            "live_parallel_multiple", "irrelevance", "live_irrelevance", "live_relevance"]


def is_relevance(cat: str) -> bool:
    return cat.endswith("relevance")


def load_category(bfcl_dir: str, cat: str):
    qs = [json.loads(l) for l in open(f"{bfcl_dir}/BFCL_v4_{cat}.json")]
    if is_relevance(cat):
        return [(q, None) for q in qs]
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
        decoded = None
        err = "malformed" if "<tool_call>" in text else "no_call"  # no_call = answered in prose
    if is_relevance(cat):  # same rule as BFCL: a call = anything that decodes to >= 1 call
        called = bool(decoded)
        ok = called if cat == "live_relevance" else not called
        return {"valid": int(ok), "parsed": int(called), "tool": int(ok),
                "error": None if ok else ("called_tool" if called else "no_call")}
    if decoded is None:
        return {"valid": 0, "parsed": 0, "tool": 0, "error": err}
    gold_names = sorted(next(iter(g)) for g in gt)
    names = [next(iter(d)) for d in decoded]
    tool_ok = int(sorted(names) == gold_names)
    res = ast_checker(q["function"], decoded, gt, Language.PYTHON, cat, "local")
    out = {"valid": int(res["valid"]), "parsed": 1, "tool": tool_ok, "error": None}
    if not res["valid"]:
        if len(names) != len(gold_names):
            out["error"] = "multiple_calls" if len(gold_names) == 1 else "wrong_call_count"
        elif not tool_ok:
            known = {f["name"] for f in q["function"]}
            out["error"] = ("wrong_tool" if set(names) <= known else "hallucinated_tool")
        else:
            out["error"] = classify(res.get("error_type", ""))
        out["checker_error"] = res.get("error_type")
        out["checker_detail"] = res.get("error")
    return out


def confidences(completion) -> dict:
    """Log-prob confidences of one vLLM CompletionOutput generated with logprobs >= 0."""
    lps, texts = [], []
    for tid, d in zip(completion.token_ids, completion.logprobs or []):
        lp = d[tid]
        lps.append(lp.logprob)
        texts.append(lp.decoded_token or "")
    if not lps:
        return {}
    # mark tokens that overlap a function-name span
    full, starts = "", []
    for t in texts:
        starts.append(len(full))
        full += t
    spans = [(m.start(1), m.end(1)) for m in re.finditer(r"<function=([^>\n]*)", full)]
    name = [lp for lp, st, t in zip(lps, starts, texts)
            if any(st < b and st + len(t) > a for a, b in spans)]
    return {"lp_sum": round(sum(lps), 4), "lp_min": round(min(lps), 4),
            "lp_name": round(sum(name), 4) if name else None,
            "lp_name_min": round(min(name), 4) if name else None}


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
    ap.add_argument("--categories", nargs="+", default=CATEGORIES,
                    help="BFCL categories, or 'transfer' for all transfer checks")
    ap.add_argument("--bfcl-dir", default="data/bfcl")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--quantization")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--logprobs", action="store_true", help="record output log-prob confidences")
    args = ap.parse_args()

    if args.categories == ["transfer"]:
        args.categories = TRANSFER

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
        outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512,
                                                    logprobs=1 if args.logprobs else None))
        gen_s = time.time() - t0
        rows = []
        for (q, gt), o in zip(items, outs):
            text = o.outputs[0].text
            r = score(text, q, gt, cat)
            if args.logprobs:
                r.update(confidences(o.outputs[0]))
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
