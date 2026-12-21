"""Sharp clean-and-query ranges from unmatched semantic outcomes.

The three archives use the same prompts, but each has its own release and
its own edit. Only marginal constraints within one arm are imposed. No
assumption about common edited locations or success across arms is made.
"""
from __future__ import annotations

import json

from experiments.claim_bounds import CONDITIONS, DATA


def identified(n: int, original: int, query: int, violations: int) -> tuple[int, int]:
    """Extremal counts passing clean and correctly classifying a query."""
    if type(n) is not int or n < 1 or any(
        type(x) is not int or not 0 <= x <= n for x in (original, query, violations)
    ):
        raise ValueError("Require a positive sample size and integer counts in [0,n]")
    few = abs(query - violations)
    many = n - abs(n - query - violations)
    return max(0, original + few - n), min(original, many)


def envelope(n: int, original: int, query: int, minimum: int) -> tuple[int, int]:
    """Allow independent violation counts in [minimum,n] for each method."""
    identified(n, original, query, minimum)
    # The two extrema occur at the closest feasible points to query and n-query.
    lower = identified(n, original, query, max(minimum, query))[0]
    upper = identified(n, original, query, max(minimum, n-query))[1]
    return lower, upper


def compare(n, left, right):
    for k in range(n+1):
        lo, hi = envelope(n, *left, k)
        a, b = envelope(n, *right, k)
        yield dict(min_violations=k, claim_min=lo, claim_max=hi, ref_min=a, ref_max=b,
                   gain_min=lo-b, gain_max=hi-a)


def report():
    path = DATA / "claimbind_v6_diffusion_sota_summary.json"
    arms = json.loads(path.read_bytes())["head_to_head_test32"]
    primary = "ClaimBind_v51"
    refs = ("SemBind_FullMask_ICML26", "SEAL_ICCV25")
    assert set(arms) == {primary, *refs}
    summary, detail = [], []
    for task in CONDITIONS:
        def get(name):
            a = arms[name]
            field = "full_pass" if name == primary else "pass"
            assert a["Clean"]["n"] == a[task]["n"] == 32
            return a["Clean"][field], a[task][field]
        claim = get(primary)
        for name in refs:
            ref = get(name)
            grid = list(compare(32, claim, ref))
            # k=n also equals the observed clean-and-attempt-rejection range.
            bound = grid[-1]
            first = next((x["min_violations"] for x in grid if x["gain_min"] > 0), None)
            summary.append(dict(task=task, reference=name, n=32, claim_clean=claim[0],
                                claim_accept=claim[1], ref_clean=ref[0], ref_accept=ref[1],
                                **{f:v for f,v in bound.items() if f != "min_violations"},
                                sufficient=first if first is not None else "none"))
            detail.extend(dict(task=task, reference=name, **x) for x in grid)
    return summary, detail


if __name__ == "__main__":
    print(json.dumps(report()[0], indent=2))
