#!/usr/bin/env python3
"""Summarise results.jsonl: pass rate per condition (with Wilson 95% intervals), per tier and per task, claim accuracy, and an exact
paired test (McNemar) between two conditions over matching (task, run) pairs.   python evals/report.py out/results.jsonl [--agent NAME]"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from itertools import combinations


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for b and c discordant pairs (one side wins b times, the other c times)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fmt(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:3.0f}%  [{100 * lo:.0f}-{100 * hi:.0f}]" if n else "-"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--agent")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.results) if l.strip()]
    if a.agent:
        rows = [r for r in rows if r["agent"] == a.agent]
    invalid = [r for r in rows if r.get("invalid")]
    rows = [r for r in rows if not r.get("invalid")]
    if invalid:
        print(f"!! {len(invalid)} runs never started ({invalid[0]['invalid']}) and are left out\n")
    bad = [r for r in rows if r.get("grader_error")]
    rows = [r for r in rows if not r.get("grader_error")]
    if bad:
        print(f"!! {len(bad)} runs had a grader error and are left out: {sorted({r['task'] for r in bad})}\n")
    conds = sorted({r["condition"] for r in rows})
    print("== pass rate by condition (Wilson 95%)")
    for c in conds:
        rs = [r for r in rows if r["condition"] == c]
        print(f"  {c:11} {fmt(sum(r['passed'] for r in rs), len(rs))}   median wall {sorted(r['wall_seconds'] for r in rs)[len(rs)//2]}s")
    print("\n== by tier")
    for tier in sorted({r["tier"] for r in rows}):
        print(f"  {tier}")
        for c in conds:
            rs = [r for r in rows if r["condition"] == c and r["tier"] == tier]
            if rs:
                print(f"    {c:11} {fmt(sum(r['passed'] for r in rs), len(rs))}")
    print("\n== by task (passes / runs)")
    tasks = sorted({r["task"] for r in rows})
    print("  " + " " * 24 + "".join(f"{c:>14}" for c in conds))
    for t in tasks:
        cells = []
        for c in conds:
            rs = [r for r in rows if r["condition"] == c and r["task"] == t]
            cells.append(f"{sum(r['passed'] for r in rs)}/{len(rs)}" if rs else "-")
        print(f"  {t:24}" + "".join(f"{x:>14}" for x in cells))
    print("\n== claim accuracy: of the runs whose grader checks a claim, how many claims were right")
    for c in conds:
        claims = [(v) for r in rows if r["condition"] == c for k, v in r.get("checks", {}).items() if k.startswith("claimed_")]
        print(f"  {c:11} {fmt(sum(claims), len(claims))}")
    print("\n== why runs failed (first failed check)")
    for c in conds:
        why = defaultdict(int)
        for r in rows:
            if r["condition"] == c and not r["passed"]:
                why[next((k for k, v in r.get("checks", {}).items() if not v), "no checks (agent produced nothing gradable)")] += 1
        print(f"  {c:11} " + (", ".join(f"{k}: {n}" for k, n in sorted(why.items(), key=lambda kv: -kv[1])) or "-"))
    if len(conds) > 1:
        print("\n== paired comparison (same task and run index); McNemar exact p, two-sided")
        by = {(r["condition"], r["task"], r["run"]): r["passed"] for r in rows}
        for x, y in combinations(conds, 2):
            keys = [(t, k) for (c, t, k) in by if c == x and (y, t, k) in by]
            b = sum(by[(x, t, k)] and not by[(y, t, k)] for t, k in keys)
            c_ = sum(by[(y, t, k)] and not by[(x, t, k)] for t, k in keys)
            print(f"  {x} vs {y}: {len(keys)} pairs, {x} only {b}, {y} only {c_}, p = {mcnemar_exact(b, c_):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
