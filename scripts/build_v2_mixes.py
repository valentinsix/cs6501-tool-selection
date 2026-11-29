#!/usr/bin/env python3
"""Build deterministic V2 subsets for V1/V2 mixture experiments.

The percentage subsets are nested (10% is contained in 25%, which is contained
in 50%) and stratified across single-normalize, single-verbatim, parallel, and
no-tool examples. Generated data stays under data/gen/, which is gitignored.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


FRACTIONS = (("10pct", 0.10), ("25pct", 0.25), ("50pct", 0.50))


def stratum(row: dict) -> str:
    if row.get("kind") == "single":
        return f"single:{row.get('value_style', 'unknown')}"
    return row.get("kind", "unknown")


def rank(seed: int, row: dict) -> str:
    return hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest()


def counts(rows: list[dict]) -> dict:
    return {
        "total": len(rows),
        "by_stratum": dict(sorted(collections.Counter(map(stratum, rows)).items())),
    }


def allocate(groups: dict[str, list[dict]], fraction: float) -> dict[str, int]:
    target = round(sum(map(len, groups.values())) * fraction)
    exact = {k: len(v) * fraction for k, v in groups.items()}
    quotas = {k: int(n) for k, n in exact.items()}
    remaining = target - sum(quotas.values())
    order = sorted(groups, key=lambda k: (-(exact[k] - quotas[k]), k))
    for key in order[:remaining]:
        quotas[key] += 1
    return quotas


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/gen/v2/train.jsonl")
    ap.add_argument("--out-dir", default="data/gen/mixes")
    ap.add_argument("--seed", type=int, default=6501)
    args = ap.parse_args()

    source = Path(args.source)
    out_dir = Path(args.out_dir)
    rows = [json.loads(line) for line in source.open() if line.strip()]
    if not rows:
        raise SystemExit(f"No rows found in {source}")
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"Duplicate IDs found in {source}")

    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    for group in groups.values():
        group.sort(key=lambda row: rank(args.seed, row))

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(source),
        "source_counts": counts(rows),
        "seed": args.seed,
        "subsets": {},
    }
    prior_ids: set[str] = set()
    for name, fraction in FRACTIONS:
        quotas = allocate(groups, fraction)
        selected_ids = {
            row["id"] for key, group in groups.items() for row in group[: quotas[key]]
        }
        if not prior_ids <= selected_ids:
            raise AssertionError("Percentage subsets must be nested")
        selected = [row for row in rows if row["id"] in selected_ids]
        path = out_dir / f"v2_{name}.jsonl"
        write_jsonl(path, selected)
        manifest["subsets"][name] = {
            "path": str(path),
            "fraction": fraction,
            **counts(selected),
        }
        prior_ids = selected_ids

    normalized = [
        row for row in rows
        if row.get("kind") == "single" and row.get("value_style") == "normalize"
    ]
    norm_path = out_dir / "v2_normalize_only.jsonl"
    write_jsonl(norm_path, normalized)
    manifest["subsets"]["normalize_only"] = {
        "path": str(norm_path),
        **counts(normalized),
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
