"""Exact paired ranges when a source must retain all five ordinary queries.

The local and global policies share each issued image. Each condition adds
a marginal count, with no independence assumption between conditions.
All reported ranges are restricted to the available releases and attempts.
"""
from __future__ import annotations

import json
from experiments.claim_bounds import CONDITIONS, DATA
from experiments.joint_bounds import compatible

EXTRA = ("JPEG90", "Blur3", "Resize0.75")
ORDINARY = ("Clean", "JPEG25", *EXTRA)


def add_condition(tables, n, global_pass, full_pass):
    """Extend (full only, global only, both) for a globally retained condition."""
    if (not all(type(z) is int for z in (n, global_pass, full_pass)) or
            not 0 <= full_pass <= global_pass == n):
        raise ValueError("The additional condition must keep every global pass")
    missing = n - full_pass
    result = set()
    for a, b, c in tables:
        if not all(type(z) is int and z >= 0 for z in (a,b,c)) or a+b+c > n:
            raise ValueError("Invalid paired counts")
        # Removing x full-only cases and y shared cases changes the two
        # types of successes differently. Other misses leave both counts unchanged.
        for x in range(min(a, missing) + 1):
            for y in range(min(c, missing-x) + 1):
                if missing-x-y <= n-a-c:
                    result.add((a-x, b+y, c-y))
    if not result:
        raise ValueError("Infeasible counts")
    return result


def interval(values):
    return min(values), max(values)


def ordinary_cost(data):
    rows = [data[k] for k in ORDINARY]
    for r in rows:
        n,g,f,e,h = (r[k] for k in ('n','g_pass','full_pass','exact_l32','contradicted'))
        if not (n == 64 and 0 <= f <= g <= n and 0 <= e <= n and 0 <= h <= n-f):
            raise ValueError("Unexpected ordinary margin")
    # At most n-exact of the additional refusals can have a decoding mismatch.
    # Every explicit conflict precludes full acceptance by construction.
    extra = sum(r["g_pass"]-r["full_pass"] for r in rows)
    exact_min = sum(max(0, r["g_pass"]-r["full_pass"]+r["exact_l32"]-r["n"]) for r in rows)
    conflict_min = sum(max(0, r["contradicted"]+r["g_pass"]-r["n"]) for r in rows)
    conflict_max = sum(min(r["contradicted"],r["g_pass"]-r["full_pass"]) for r in rows)
    out = {k:sum(r[k] for r in rows) for k in ("n","g_pass","full_pass","exact_l32")}
    return dict(**out,extra=extra,exact_among_extra_at_least=exact_min,
                conflicts_among_extra=(conflict_min, conflict_max))


def study():
    previous = DATA.parent / "run_v5_1_forensic" / "claimbind_v5_summary.json"
    data = json.loads(previous.read_bytes())["test64"]
    merged = json.loads((DATA/"claimbind_v6_diffusion_sota_summary.json").read_bytes())
    for t in ("Clean", "JPEG25", "RealisticRecolor", "ObjectRemoval"):
        x = merged["claimbind_test64"][t]
        for k in ("n", "full_pass", "g_pass", "contradicted", "exact_l32"):
            if data[t][k] != x[k]:
                raise ValueError(f"Different shared data for {t}/{k}")
    counts = ordinary_cost(data)
    summary = {}
    for t in CONDITIONS:
        pairs = compatible(t)
        for key in EXTRA:
            r = data[key]
            pairs = add_condition(pairs, r["n"], r["g_pass"], r["full_pass"])
        summary[t] = dict(full=interval([a+c for a,b,c in pairs]),
                          global_only=interval([b+c for a,b,c in pairs]),
                          gain=interval([a-b for a,b,c in pairs]))
    return dict(ordinary=counts, five_ordinary_and_refuse=summary)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
