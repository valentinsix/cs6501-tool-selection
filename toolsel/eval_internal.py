"""Internal validation on our held-out synthetic families (BFCL: toolsel.eval_bfcl).
Scores single-call, parallel (multiset of calls) and none (correct = no call) examples.

  python -m toolsel.eval_internal --model Qwen/Qwen3.5-0.8B --data data/gen/v1/val.jsonl \
         [--out results.json] [--limit N]

--model is a HF id or a local dir (e.g. a run's merged/ folder). Greedy decoding, same prompt
as training (toolsel.format.render_prompt).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

from toolsel.data.pipeline import _norm, calls_match_multi, example_calls
from toolsel.format import ParseError, parse_tool_calls, render_prompt


def score(pred_text: str, ex: dict) -> dict:
    kind, gold = ex.get("kind", "single"), example_calls(ex)
    try:
        calls = parse_tool_calls(pred_text, ex["tools"])
    except ParseError:
        calls = None
    if kind == "none":  # correct = answer in text, no call
        ok = int(calls is None and "<tool_call>" not in pred_text)
        return {"parsed": 1, "tool": ok, "args": ok, "exact": ok, "error": None if ok else "called_tool"}
    if calls is None:
        err = "malformed" if "<tool_call>" in pred_text else "no_call"
        return {"parsed": 0, "tool": 0, "args": 0, "exact": 0, "error": err}
    if kind == "parallel":
        tool_ok = int(sorted(c["name"] for c in calls) == sorted(g["name"] for g in gold))
        ok = int(tool_ok and calls_match_multi(calls, gold))
        err = None if ok else ("wrong_call_count" if len(calls) != len(gold) else
                               "wrong_tool" if not tool_ok else "wrong_arguments")
        return {"parsed": 1, "tool": tool_ok, "args": ok, "exact": ok, "error": err}
    gold = gold[0]
    call = calls[0]
    tool_ok = int(len(calls) == 1 and call["name"] == gold["name"])
    pa, ga = _norm(call["arguments"]), _norm(gold["arguments"])
    args_ok = int(tool_ok and pa == ga)
    if not tool_ok:
        err = "wrong_tool" if call["name"] in {t["name"] for t in ex["tools"]} else "hallucinated_tool"
        if len(calls) != 1:
            err = "multiple_calls"
    elif args_ok:
        err = None
    elif set(pa) - set(ga):
        err = "extra_args"
    elif set(ga) - set(pa):
        err = "missing_args"
    else:
        err = "wrong_values"
    return {"parsed": 1, "tool": tool_ok, "args": args_ok, "exact": args_ok, "error": err}


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        n = len(rs)
        out = {"n": n}
        for k in ["parsed", "tool", "exact"]:
            out[k] = round(sum(r[k] for r in rs) / max(1, n), 4)
        errs = defaultdict(int)
        for r in rs:
            if r["error"]:
                errs[r["error"]] += 1
        out["errors"] = dict(errs)
        return out
    res = {"overall": agg(rows)}
    for key in ["kind", "distractor_type", "n_tools"]:
        groups = defaultdict(list)
        for r in rows:
            groups[str(r[key])].append(r)
        res[f"by_{key}"] = {k: agg(v) for k, v in sorted(groups.items())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    rows = [json.loads(l) for l in open(args.data) if l.strip()][:args.limit]
    llm = LLM(model=args.model, max_model_len=args.max_model_len, seed=0,
              gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    prompts = [render_prompt(tok, r["query"], r["tools"]) for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=512))
    scored = []
    for r, o in zip(rows, outs):
        s = score(o.outputs[0].text, r)
        scored.append({**s, "id": r["id"], "kind": r.get("kind", "single"),
                       "distractor_type": r["distractor_type"],
                       "n_tools": r["n_tools"], "output": o.outputs[0].text})
    summary = {"model": args.model, "data": args.data, **summarize(scored)}
    print(json.dumps(summary, indent=2))
    if args.out:
        json.dump({**summary, "predictions": scored}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
