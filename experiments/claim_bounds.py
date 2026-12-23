"""Partial identification of the incremental benefit from verifying local claims.

Only totals for nested global and full verdicts are used. The number of
completed semantic edits must be determined independently of these verdicts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "reports" / "legacy" / "run_v6_diffusion_sota"
CONDITIONS = ("RealisticRecolor", "DiffusionRecolor", "DiffusionObjectSwap", "ObjectRemoval")


def bounds(n: int, extra: int, clean: int, completed: int) -> tuple[int, int]:
    """Sharp bounds on |extra rejections ∩ clean accepts ∩ completed edits|."""
    if not all(isinstance(x, int) and 0 <= x <= n for x in (n, extra, clean, completed)):
        raise ValueError("Counts must be integers in [0,n]")
    return max(0, extra + clean + completed - 2 * n), min(extra, clean, completed)


def minimum_completed(n: int, extra: int, clean: int, target: int = 1) -> int | None:
    """Smallest edit-completion count guaranteeing at least target such cases."""
    bounds(n, extra, clean, 0)
    if not isinstance(target, int) or target < 1:
        raise ValueError("Expected a positive target")
    k = 2 * n - extra - clean + target
    return k if k <= n else None


def evidence():
    obj = json.loads((DATA / "claimbind_v6_diffusion_sota_summary.json").read_bytes())
    points = obj["claimbind_test64"]
    n, c = points["Clean"]["n"], points["Clean"]["full_pass"]
    for task in CONDITIONS:
        p = points[task]
        if p["n"] != n or not 0 <= p["full_pass"] <= p["g_pass"] <= n:
            raise ValueError("The same source set and nested decisions are required")
        yield task, n, p["g_pass"] - p["full_pass"], c


def report(completed: int | None = None):
    for task, n, extra, clean in evidence():
        need = minimum_completed(n, extra, clean)
        print(task, "additional", extra, "completions to guarantee one", need)
        if completed is not None:
            print("  assumed completions", completed, "count bounds", bounds(n, extra, clean, completed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--completed", type=int, help="hypothetical count for each condition")
    args = parser.parse_args()
    report(args.completed)
