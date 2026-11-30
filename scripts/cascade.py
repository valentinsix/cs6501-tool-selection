"""Offline cascade: the small model answers; low-confidence requests are re-sent to a large model.

  python scripts/cascade.py --small results/bfcllp_v1-r16-e2-lr1e4.json \
         --large results/bfcl_base-9b-fp8.json [--signal lp_name] [--out results/cascade_X.json]

Both files are eval_bfcl outputs on the same BFCL questions (the small one run with --logprobs).
A request is deferred when the small model's confidence < threshold; outputs without a parsed call
are always deferred. Per threshold: BFCL accuracy (unweighted mean of Multiple and Live Multiple,
as in RESULTS.md), fraction deferred, and mean latency per request = small + deferred * large
(sequential cascade, mean single-request latencies from results/eff_vllm_*.json).
Also reports each signal's AUROC for predicting a correct answer.
"""

from __future__ import annotations

import argparse
import json
import math

SIGNALS = ["lp_name", "lp_name_min", "lp_sum", "lp_min"]


def conf(p: dict, signal: str) -> float:
    v = p.get(signal)
    return -math.inf if v is None or not p.get("parsed") else v


def auroc(pos: list[float], neg: list[float]) -> float:
    pairs = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    pairs.sort(key=lambda x: x[0])
    rank_sum, i = 0.0, 0
    while i < len(pairs):  # average ranks for ties
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        rank_sum += sum(1 for k in range(i, j) if pairs[k][1]) * (i + j + 1) / 2
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / max(1, n1 * n0)


def mean_acc(rows: list[tuple[str, int]]) -> float:
    cats = sorted({c for c, _ in rows})
    return sum(sum(v for c2, v in rows if c2 == c) / sum(1 for c2, _ in rows if c2 == c)
               for c in cats) / len(cats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    ap.add_argument("--signal", default="lp_name", choices=SIGNALS)
    ap.add_argument("--small-latency", default="results/eff_vllm_v1-r16-e3.json")
    ap.add_argument("--large-latency", default="results/eff_vllm_base-9b-fp8.json")
    ap.add_argument("--out")
    args = ap.parse_args()

    small = {(p["category"], p["id"]): p for p in json.load(open(args.small))["predictions"]}
    large = {(p["category"], p["id"]): p for p in json.load(open(args.large))["predictions"]}
    keys = sorted(small.keys() & large.keys())
    assert len(keys) == len(small), "small and large were not run on the same questions"
    t_s = json.load(open(args.small_latency))["latency_mean_s"]
    t_l = json.load(open(args.large_latency))["latency_mean_s"]

    aurocs = {}
    for s in SIGNALS:
        pos = [conf(small[k], s) for k in keys if small[k]["valid"]]
        neg = [conf(small[k], s) for k in keys if not small[k]["valid"]]
        pos = [max(v, -1e9) for v in pos]
        neg = [max(v, -1e9) for v in neg]
        aurocs[s] = round(auroc(pos, neg), 4)

    order = sorted(keys, key=lambda k: conf(small[k], args.signal))  # least confident first
    curve = []
    n = len(keys)
    for pct in range(0, 101, 5):
        deferred = set(order[:round(n * pct / 100)])
        # an unparsed output is always deferred
        deferred |= {k for k in keys if conf(small[k], args.signal) == -math.inf}
        rows = [(k[0], (large if k in deferred else small)[k]["valid"]) for k in keys]
        frac = len(deferred) / n
        curve.append({"target_defer_pct": pct, "deferred": round(frac, 4),
                      "accuracy": round(mean_acc(rows), 4),
                      "latency_mean_s": round(t_s + frac * t_l, 4)})
    ref = {"small": round(mean_acc([(k[0], small[k]["valid"]) for k in keys]), 4),
           "large": round(mean_acc([(k[0], large[k]["valid"]) for k in keys]), 4),
           "small_latency_s": t_s, "large_latency_s": t_l}

    print(f"signal={args.signal}  AUROC (correct vs wrong): {aurocs}")
    print(f"small alone {ref['small']:.3f} @ {t_s:.2f}s   large alone {ref['large']:.3f} @ {t_l:.2f}s")
    print("deferred  accuracy  latency_s")
    for c in curve:
        print(f"{c['deferred']:8.2f}  {c['accuracy']:8.3f}  {c['latency_mean_s']:9.3f}")
    if args.out:
        json.dump({"small": args.small, "large": args.large, "signal": args.signal,
                   "auroc": aurocs, "reference": ref, "curve": curve},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
