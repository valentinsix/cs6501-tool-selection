"""Keep a fraction of one example kind in a jsonl file (others untouched).

  python scripts/subsample_kind.py IN OUT --kind none --frac 0.5 [--seed 0]
"""
import argparse
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("out")
ap.add_argument("--kind", required=True)
ap.add_argument("--frac", type=float, required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.inp) if l.strip()]
idx = [i for i, r in enumerate(rows) if r.get("kind") == a.kind]
drop = set(random.Random(a.seed).sample(idx, len(idx) - round(a.frac * len(idx))))
with open(a.out, "w") as f:
    for i, r in enumerate(rows):
        if i not in drop:
            f.write(json.dumps(r) + "\n")
print(f"{a.kind}: kept {len(idx) - len(drop)}/{len(idx)}; total {len(rows) - len(drop)}")
