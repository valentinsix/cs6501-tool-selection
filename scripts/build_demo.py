"""Build the BFCL demo page from recorded predictions (results/bfcl_*.json, bfclx_*.json).

  python scripts/build_demo.py            # writes demo/toolsel-demo.html
  python scripts/build_demo.py show       # list candidate examples for demo/featured.json
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, ".")
from toolsel.format import parse_tool_calls, ParseError

B = Path("data/bfcl")
MODELS = ["base-0.8b", "v1-r16-e3", "v12-r16-e2", "base-2b", "base-4b", "base-9b-fp8"]
CATS = ["multiple", "live_multiple", "parallel", "parallel_multiple", "irrelevance", "live_irrelevance"]

def load(cat):
    qs = [json.loads(l) for l in open(B / f"BFCL_v4_{cat}.json")]
    pa = B / "possible_answer" / f"BFCL_v4_{cat}.json"
    gt = {d["id"]: d["ground_truth"] for d in map(json.loads, open(pa))} if pa.exists() else {}
    return qs, gt

preds = {}
for m in MODELS:
    for f in [f"results/bfcl_{m}.json", f"results/bfclx_{m}.json"]:
        for p in json.load(open(f))["predictions"]:
            preds[(m, p["id"])] = p

def answer(m, q):
    p = preds[(m, q["id"])]
    out = p["output"]
    if "</think>" in out:
        out = out.split("</think>", 1)[1]
    try:
        calls = [[c["name"], c["arguments"]] for c in parse_tool_calls(out, q["function"])]
        text = None
    except ParseError:
        calls, text = [], out.strip()[:600]
    return {"ok": bool(p["valid"]), "err": p.get("error"), "calls": calls, "text": text}

def tool(t):
    props = t.get("parameters", {}).get("properties", {})
    req = set(t.get("parameters", {}).get("required", []))
    return {"name": t["name"], "desc": t.get("description", "")[:400],
            "params": [[k, v.get("type", ""), k in req] for k, v in props.items()]}

rows = []
for cat in CATS:
    qs, gt = load(cat)
    for q in qs:
        msgs = q["question"][0]
        user = "\n".join(m["content"] for m in msgs if m["role"] == "user")
        sysm = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        g = [[n, {k: v[0] if v else None for k, v in a.items()}] for d in gt.get(q["id"], []) for n, a in d.items()]
        rows.append({"id": q["id"], "cat": cat, "q": user, "sys": sysm[:500] or None,
                     "tools": [tool(t) for t in q["function"]], "gold": g,
                     "ans": {m: answer(m, q) for m in MODELS}})

def ok(r, m): return r["ans"][m]["ok"]
def err(r, m): return r["ans"][m]["err"]
stories = {
    "prose": [r for r in rows if r["cat"] in ("multiple", "live_multiple") and err(r, "base-0.8b") == "no_call"
              and ok(r, "v12-r16-e2") and ok(r, "v1-r16-e3") and len(r["tools"]) >= 3],
    "lookalike": [r for r in rows if r["cat"] == "live_multiple" and err(r, "base-0.8b") == "wrong_tool"
                  and ok(r, "v12-r16-e2") and ok(r, "v1-r16-e3") and len(r["tools"]) >= 4],
    "parallel": [r for r in rows if r["cat"] == "parallel" and err(r, "v1-r16-e3") == "wrong_call_count"
                 and ok(r, "v12-r16-e2")],
    "irrelevant": [r for r in rows if r["cat"] == "irrelevance" and not ok(r, "v1-r16-e3") and ok(r, "v12-r16-e2")],
    "values": [r for r in rows if r["cat"] == "live_multiple" and err(r, "v12-r16-e2") == "wrong_values"
               and ok(r, "base-9b-fp8")],
}
if sys.argv[1:] == ["show"]:
    for k, v in stories.items():
        print("==", k, len(v))
        for r in v[:12]:
            print(" ", r["id"], len(r["tools"]), "|", r["q"][:150].replace("\n", " "))
            for m in ["base-0.8b", "v1-r16-e3", "v12-r16-e2", "base-9b-fp8"]:
                a = r["ans"][m]; print("     ", m, a["ok"], a["err"], json.dumps(a["calls"])[:160] if a["calls"] else (a["text"] or "")[:120])
    sys.exit()

featured = json.load(open("demo/featured.json"))  # [[story, id, caption], ...]
LANES = ["base-0.8b", "v1-r16-e3", "v12-r16-e2", "base-9b-fp8"]
SHOWN = ["multiple", "live_multiple", "parallel", "irrelevance"]
rng = random.Random(0)
keep = {f[1] for f in featured}
for cat in CATS:  # sample over all categories so the draw is reproducible, then show a subset
    ids = [r["id"] for r in rows if r["cat"] == cat]
    keep |= set(rng.sample(ids, min(60, len(ids))))
out = []
for r in rows:
    if r["id"] not in keep or (r["cat"] not in SHOWN and r["id"] not in {f[1] for f in featured}):
        continue
    r["ans"] = {m: r["ans"][m] for m in LANES}
    for a in r["ans"].values():
        if a["text"]:
            a["text"] = a["text"][:220]
    r["tools"] = [t["name"] for t in r["tools"]]
    r.pop("sys", None)
    out.append(r)
summary = {}
for m in MODELS:
    s = {}
    for f in [f"results/bfcl_{m}.json", f"results/bfclx_{m}.json"]:
        for c, v in json.load(open(f))["categories"].items():
            s[c] = round(100 * v["accuracy"], 1)
    em = "v1-r16-e3" if m == "v12-r16-e2" else m  # same architecture; v12 not benchmarked separately
    e = json.load(open(f"results/eff_vllm_{em}.json")); h = json.load(open(f"results/eff_hf_{em}.json"))
    summary[m] = {"acc": s, "p50": e["latency_p50_s"], "rps": e["requests_per_s"], "gb": h["peak_gb"]}
data = json.dumps({"featured": [f[1] for f in featured], "rows": out, "summary": summary}, separators=(",", ":"))
html = open("demo/template.html").read().replace("__DATA__", data.replace("</", "<\\/"))
open("demo/toolsel-demo.html", "w").write(html)
print(len(out), "questions ->", "demo/toolsel-demo.html", len(html) // 1024, "KB")
