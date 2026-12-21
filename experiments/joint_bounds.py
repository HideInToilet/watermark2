"""Identify paired ClaimBind utility from nested aggregate decisions.

A source succeeds if its clean and JPEG25 versions pass and a specified edit
attempt is rejected. The endpoint counts attempts and does not presume edit
completion. All compatible joint tables are retained for each disjoint stratum.
"""
from __future__ import annotations

import itertools
import json
from functools import lru_cache
from math import comb
from pathlib import Path

from experiments.claim_bounds import CONDITIONS, DATA


def partitions(n, d, r, passed):
    """Allocate n positions to extra refusals, global refusals and full passes."""
    for extra in range(max(0, n-r-passed), min(n, d)+1):
        for reject in range(max(0, n-extra-passed), min(n-extra, r)+1):
            yield extra, reject, n-extra-reject


def joint_tables(n: int, clean: int, jpeg_global: int, jpeg: int, edited_global: int,
                 edited: int) -> set[tuple[int, int, int]]:
    """Return all (full-only successes, global-only successes, both).

    Clean global acceptance must cover the stratum. Both policy variants
    process each source. Every full pass implies a global pass.
    """
    if not all(type(i) is int and 0 <= i <= n
               for i in (n, clean, jpeg_global, jpeg, edited_global, edited)):
        raise ValueError("Invalid count")
    if jpeg > jpeg_global or edited > edited_global:
        raise ValueError("Full acceptances cannot exceed global acceptances")
    extra = edited_global-edited
    reject = n-edited_global
    possible = set()
    # Sources fall into three groups. Both policies keep both ordinary copies
    # in group A, only the global policy does in B, and neither does in C.
    for a in range(max(0, clean+jpeg-n), min(clean, jpeg)+1):
        b, c = jpeg_global-a, n-jpeg_global
        for cd, cr, cp in partitions(c, extra, reject, edited):
            d, r, p = extra-cd, reject-cr, edited-cp
            for bd, br, bp in partitions(b, d, r, p):
                ad, ar, ap = d-bd, r-br, p-bp
                assert ad+ar+ap == a
                possible.add((ad, br, ar))
    assert possible
    return possible


def difference(gain: int, loss: int, n: int, completed: int) -> tuple[int, int]:
    """Sharp net gain range if exactly completed edit attempts meet a rubric."""
    if not all(type(v) is int and 0 <= v <= n for v in (gain, loss, n, completed)) or gain+loss > n:
        raise ValueError("Invalid paired-completion counts")
    # To minimize, fill losses first, then ties, then gains. Reverse to maximize.
    return (max(-completed, -loss, gain-loss-(n-completed)),
            min(completed, gain, gain-loss+(n-completed)))


@lru_cache(None)
def sign_p(a: int, b: int) -> float:
    """Two-sided exact paired p under independent symmetric discordant signs."""
    total = a+b
    return min(1., 2*sum(comb(total, j) for j in range(min(a, b)+1))/2**total)


def strata():
    data = json.loads((DATA/"claimbind_v6_diffusion_sota_summary.json").read_bytes())
    total = data["claimbind_test64"]
    first = data["head_to_head_test32"]["ClaimBind_v51"]
    fields = ("n", "g_pass", "full_pass")
    rest = {t: {v: row[v]-first[t][v] for v in fields} for t, row in total.items()}
    return first, rest


def compatible(task: str):
    if task not in CONDITIONS:
        raise ValueError("Unknown edit condition")
    arms = []
    for stratum in strata():
        clean, jpeg, edit = (stratum[t] for t in ("Clean", "JPEG25", task))
        n = clean["n"]
        if not (clean["g_pass"] == n == jpeg["n"] == edit["n"] == 32):
            raise ValueError("Requires all clean global accepts and two disjoint 32-source strata")
        arms.append(joint_tables(n, clean["full_pass"], jpeg["g_pass"], jpeg["full_pass"],
                                 edit["g_pass"], edit["full_pass"]))
    return {tuple(x+y for x, y in zip(u, v, strict=True)) for u, v in itertools.product(*arms)}


def summary(task: str):
    pairs = compatible(task)
    full = [a+c for a, b, c in pairs]
    global_only = [b+c for a, b, c in pairs]
    delta = [a-b for a, b, c in pairs]
    limits = []
    for s in range(65):
        bounds = [difference(a, b, 64, s) for a, b, _ in pairs]
        limits.append((min(p[0] for p in bounds), max(p[1] for p in bounds)))
    assert (min(delta), max(delta)) == limits[64]
    return dict(task=task, n=64, compatible_tables=len(pairs), full_min=min(full), full_max=max(full),
                global_min=min(global_only), global_max=max(global_only),
                net_min=min(delta), net_max=max(delta), p_max=max(sign_p(a, b) for a, b, _ in pairs),
                min_successes=next((i for i, (lo, _) in enumerate(limits) if lo > 0), None),
                completion_bounds=limits)


if __name__ == "__main__":
    for name in CONDITIONS:
        v = summary(name)
        v.pop("completion_bounds")
        print(json.dumps(v, sort_keys=True))
