"""Exploratory model judgements. The reference labels are not human ground truth."""
from __future__ import annotations

import csv
import json

from experiments.claim_pairs import DEFAULT, NORMAL, EDITS, read

DIFFUSION = EDITS[1:3]
COLUMNS = ("source", "task", "review", "original", "change", "goal")
LABELS = ("Y", "N", "U")


def read_review(path):
    with path.open(encoding="utf-8", newline="") as f:
        data = list(csv.DictReader(f))
    if len(data) != 128 or any(set(r) != set(COLUMNS) for r in data):
        raise ValueError("Expected 128 paired inspections")
    if {r["review"] for r in data} != {str(i) for i in range(1, 129)}:
        raise ValueError("Missing review numbers")
    expected = {(f"S{i:02d}", t) for i in range(1, 65) for t in DIFFUSION}
    if {(r["source"], r["task"]) for r in data} != expected:
        raise ValueError("Missing reviewed pair")
    for r in data:
        if (r["original"] not in LABELS or r["change"] not in ("V","P","U") or
                r["goal"] not in LABELS or (r["original"] != "Y" and r["change"] == "P")):
            raise ValueError("Invalid judgement")
    return data


def strict(r):
    return r["change"] if r["original"] == "Y" else "U"


def net_range(examples):
    """Bound net utility over all completions of the unknowns, preserving pairs.

    Tuples give (global normal, full normal, global query, full query, label).
    A success requires all normal passes and the correct edit decision.
    """
    lo = hi = known = 0
    penalties = []
    for gn, fn, g, f, y in examples:
        if y not in ("P", "V", "U") or not (0 <= fn <= gn <= 1 and 0 <= f <= g <= 1):
            raise ValueError("Expected nested decisions and P/V/U labels")
        delta = {"V":fn*(1-f)-gn*(1-g), "P":fn*f-gn*g}
        if y == "U":
            lo += min(delta.values())
            hi += max(delta.values())
        else:
            known += delta[y]
            lo += delta[y]
            hi += delta[y]
            penalties.append(delta[y]-min(delta.values()))
    lower = lo
    failures = 0
    for penalty in sorted(penalties, reverse=True):
        if lower <= 0:
            break
        lower -= penalty
        failures += 1
    return dict(known_net=known, lower=lo, upper=hi,
                flips_to_nonpositive=failures if lower <= 0 else None)


def study(rows, reviews):
    decisions = {(r["source"], r["task"]):r for r in rows}
    seen = {}
    for r in reviews:
        s = r["source"]
        if seen.setdefault(s, r["original"]) != r["original"]:
            raise ValueError("Disagreement across repeated originals")
    def keep(s, mode):
        return int(all(decisions[s,t][mode] for t in NORMAL))
    def counts(group):
        return {"n":len(group), **{k:sum(decisions[r["source"],r["task"]][k] for r in group)
                                      for k in ("global_pass","full")}}
    out = {"original":{}}
    for label in LABELS:
        subset = [s for s in seen if seen[s] == label]
        out["original"][label] = dict(n=len(subset), clean=sum(decisions[s,"Clean"]["full"] for s in subset),
                                       five=sum(keep(s,"full") for s in subset))
    for t in DIFFUSION:
        g = [r for r in reviews if r["task"] == t]
        component = {}
        for var, states in (("change", ("V","P","U")), ("strict", ("V","P","U")), ("goal", LABELS)):
            component[var] = {a:counts([r for r in g if (strict(r) if var == "strict" else r[var]) == a])
                              for a in states}
        cases = []
        for r in g:
            s = r["source"]
            q = decisions[s,t]
            cases.append((keep(s,"global_pass"),keep(s,"full"),q["global_pass"],q["full"],strict(r)))
        component["joint"] = net_range(cases)
        component["query_only"] = net_range([(1,1,x[2],x[3],x[4]) for x in cases])
        component["goal_with_preserved_claims"] = counts([r for r in g if r["goal"] == "Y" and strict(r)=="P"])
        component["violation_without_goal"] = counts([r for r in g if r["goal"]=="N" and strict(r)=="V"])
        out[t] = component
    return out


if __name__ == "__main__":
    print(json.dumps(study(read(),read_review(DEFAULT.with_name("visual.csv"))), indent=2))
