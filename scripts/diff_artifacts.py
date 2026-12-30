#!/usr/bin/env python3
"""Diff two result artefacts cell by cell and print only what moved.

Used by the review round 1 driver to answer the reviewers' question precisely: after the seeded-MC re-run,
which printed cell changed and by how much? Numeric leaves closer than the printed precision of the tables
(3 decimals for gains, 2 for shares) are reported separately from those that actually move a printed value.

    python3 scripts/diff_artifacts.py --old results/archive/x/stageb.json --new results/cc/stageb.json \
        --keys rows,auc --tol 5e-4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--keys", default="", help="comma-separated top-level sections to inspect (default: all)")
    ap.add_argument("--tol", type=float, default=5e-4)
    args = ap.parse_args()

    old = json.loads(Path(args.old).read_text())
    new = json.loads(Path(args.new).read_text())
    want = [k.strip() for k in args.keys.split(",") if k.strip()] or None

    o = {k: v for k, v in leaves(old) if want is None or any(k.startswith(w) for w in want)}
    n = {k: v for k, v in leaves(new) if want is None or any(k.startswith(w) for w in want)}

    rows = []
    for key in sorted(set(o) | set(n)):
        a, b = o.get(key), n.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            d = float(b) - float(a)
            if abs(d) > args.tol:
                rows.append(("MOVED", key, a, b, d))
            elif abs(d) > 0:
                rows.append(("sub-tol", key, a, b, d))
        elif a != b:
            rows.append(("text", key, a, b, None))

    moved = [r for r in rows if r[0] == "MOVED"]
    sub = [r for r in rows if r[0] == "sub-tol"]
    print(f"{Path(args.old).name} -> {Path(args.new).name}: {len(moved)} cell(s) moved beyond tol={args.tol}, "
          f"{len(sub)} below it, {len([r for r in rows if r[0] == 'text'])} text difference(s)")
    for tag, key, a, b, d in moved[:80]:
        print(f"  {tag:6s} {key:70s} {a!r:>22} -> {b!r:>22}  (d={d:+.3e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
