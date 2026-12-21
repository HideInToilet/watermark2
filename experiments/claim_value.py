"""Claim-level value with independently judged, possibly unknown edit outcomes.

The unit is one source, including its original, JPEG25 and one processed
image. Both readers should keep the original and JPEG. On the last image
they should accept a preserved claim and reject a violated one. A failed
editing attempt does not by itself establish either label.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from pathlib import Path

from experiments.joint_bounds import CONDITIONS, compatible, strata

COLUMNS = ("source", "global_clean", "full_clean", "global_jpeg", "full_jpeg",
           "global_query", "full_query", "truth")
TRUTH = ("preserved", "violated", "unknown")


def pattern_counts(n: int, clean: int, jpeg_global: int, jpeg: int,
                   edit_global: int, edit: int) -> set[tuple[int, int, int]]:
    """Feasible (x,b,y) from the ordinary and query margins.

    A: both readers keep the clean and JPEG copies. B: only global does.
    D: only the global reader accepts the query. R: both reject the query.
    x counts A intersect D, b counts B, y counts B intersect R.
    """
    data = (n, clean, jpeg_global, jpeg, edit_global, edit)
    if not all(type(v) is int and 0 <= v <= n for v in data):
        raise ValueError("Bad counts")
    if jpeg > jpeg_global or edit > edit_global:
        raise ValueError("The full rule must be nested inside the global rule")
    d, r = edit_global - edit, n - edit_global
    choices = set()
    for a in range(max(0, clean + jpeg - n), min(clean, jpeg) + 1):
        b = jpeg_global - a
        for x in range(min(a, d) + 1):
            for y in range(min(b, r) + 1):
                # Residual A can use only R or joint passes, residual B can
                # use only D or joint passes. The third row is unrestricted.
                if a-x <= r-y+edit and b-y <= d-x+edit:
                    choices.add((x, b, y))
    return choices


def semantic_bound(n: int, x: int, b: int, y: int, violated: int) -> tuple[int, int]:
    """Sharp gain range for exactly 'violated' material changes among n."""
    if not all(type(v) is int and 0 <= v <= n for v in (n, x, b, y, violated)):
        raise ValueError("Invalid counts")
    if x + b > n or y > b:
        raise ValueError("Invalid intersections")
    # From preserved to violated: +2 on A/D, -1 on B/R, +1 on B outside R.
    increments = [-1]*y + [0]*(n-x-b) + [1]*(b-y) + [2]*x
    base = -x - (b-y)
    return base+sum(increments[:violated]), base+sum(increments[n-violated:])


def conflict(n: int, global_accept: int, full_accept: int, c: int,
             x: int) -> tuple[int, int, int, int]:
    """Intersection bounds since a reported contradiction excludes a full pass."""
    if not (0 <= full_accept <= global_accept <= n and 0 <= c <= n-full_accept
            and 0 <= x <= global_accept-full_accept):
        raise ValueError("Incompatible conflict counts")
    d = global_accept - full_accept
    return (max(0, c-(n-global_accept)), min(c, d),
            max(0, c-(n-full_accept-x)), min(c, x))


def study(task: str):
    """Identify the ranges using disjoint 32-source strata whenever available."""
    if task not in CONDITIONS:
        raise ValueError("Unknown condition")
    first, rest = strata()
    bank = [first, rest]
    options = []
    for group in bank:
        c, j, e = (group[t] for t in ("Clean", "JPEG25", task))
        if not (c["n"] == j["n"] == e["n"] == c["g_pass"] == 32):
            raise ValueError("Expected two disjoint 32-source strata with clean global retention")
        options.append(pattern_counts(32, c["full_pass"], j["g_pass"], j["full_pass"],
                                      e["g_pass"], e["full_pass"]))
    triples = {tuple(a+b for a, b in zip(g, h, strict=True))
               for g, h in itertools.product(*options)}
    if {(x, y) for x, _, y in triples} != {(a, b) for a, b, _ in compatible(task)}:
        raise ArithmeticError("Independent intersection counts disagree")
    # Some inherited conditions have conflict counts only for the full panel.
    from experiments.claim_bounds import DATA
    total = json.loads((DATA/"claimbind_v6_diffusion_sota_summary.json").read_bytes())
    e = total["claimbind_test64"][task]
    if "contradicted" in first[task]:
        def piece(i, choice):
            h = bank[i][task]
            v = first[task]["contradicted"]
            return conflict(32, h["g_pass"], h["full_pass"],
                            v if i == 0 else e["contradicted"]-v, choice[0])
        conflicts = [tuple(a+b for a, b in zip(piece(0, g), piece(1, h), strict=True))
                     for g, h in itertools.product(*options)]
    else:
        conflicts = [conflict(64, e["g_pass"], e["full_pass"], e["contradicted"], x)
                     for x, _, _ in triples]
    limits = []
    for v in range(65):
        feasible = [semantic_bound(64, x, b, y, v) for x, b, y in triples]
        limits.append((min(p[0] for p in feasible), max(p[1] for p in feasible)))
    xvals = [x for x, _, _ in triples]
    need = [x+b for x, b, _ in triples]
    if min(xvals) == 0:
        raise ValueError("Positive incremental gain is infeasible for at least one table")
    best = [max((x+b)//2 + 1, b+1 if b >= x else 0) for x, b, _ in triples]
    return dict(task=task, n=64, additional=e["g_pass"]-e["full_pass"],
                contradicted=e["contradicted"], with_conflict_min=min(p[0] for p in conflicts),
                with_conflict_max=max(p[1] for p in conflicts),
                kept_conflict_min=min(p[2] for p in conflicts),
                kept_conflict_max=max(p[3] for p in conflicts),
                paired_extra_min=min(xvals), paired_extra_max=max(xvals),
                informative_min=min(need), informative_max=max(need),
                favorable_min=min(best), favorable_max=max(best),
                net_min=-max(need), net_max=max(xvals),
                min_violations=next((v for v, pair in enumerate(limits) if pair[0] > 0), None),
                semantic_bounds=limits)


def adjudicate(rows: list[dict[str, str]]) -> dict[str, int]:
    """Exact finite-cohort gain interval, with no completion assumptions for unknowns."""
    seen = set()
    count = Counter()
    low = high = 0
    if not rows:
        raise ValueError("No observations")
    for row in rows:
        if set(row) != set(COLUMNS) or row["truth"] not in TRUTH:
            raise ValueError("Invalid adjudication row")
        source = (row["source"] or "").strip()
        if not source or source in seen:
            raise ValueError("Supply one distinct source per row")
        seen.add(source)
        if any(row[key] not in ("0", "1") for key in COLUMNS[1:7]):
            raise ValueError("Decisions must be binary")
        g, f, j, k, a, b = (int(row[key]) for key in COLUMNS[1:7])
        if f > g or k > j or b > a:
            raise ValueError("Full accepted where global did not")
        def change(expected: int) -> int:
            return f*k*(b == expected) - g*j*(a == expected)
        preserve, violate = change(1), change(0)
        if preserve != violate:
            if preserve == -1 and violate == 1:
                count["both_ordinary_extra_query"] += 1
            else:
                count["global_only_ordinary"] += 1
            if row["truth"] == "unknown":
                count["unknown_informative"] += 1
        candidates = {"preserved": [preserve], "violated": [violate],
                      "unknown": [preserve, violate]}[row["truth"]]
        low += min(candidates)
        high += max(candidates)
    return dict(n=len(rows), both_ordinary_extra_query=count["both_ordinary_extra_query"],
                global_only_ordinary=count["global_only_ordinary"],
                unknown_informative=count["unknown_informative"], net_min=low, net_max=high)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="One task and one row per source, CSV")
    args = parser.parse_args()
    if args.rows:
        with args.rows.open(encoding="utf-8-sig", newline="") as h:
            data = csv.DictReader(h)
            if data.fieldnames != list(COLUMNS):
                raise ValueError("Expected CSV columns: " + ",".join(COLUMNS))
            print(json.dumps(adjudicate(list(data)), sort_keys=True))
    else:
        for task in CONDITIONS:
            out = study(task)
            out.pop("semantic_bounds")
            print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()
