"""Recover paired outcomes on a fixed panel. No image or prompt export is required."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

NORMAL = ("Clean", "JPEG90", "JPEG25", "Blur3", "Resize0.75")
EDITS = ("RealisticRecolor", "DiffusionRecolor", "DiffusionObjectSwap", "ObjectRemoval")
TASKS = NORMAL + EDITS
FIELDS = ("source", "task", "detected", "global_pass", "crc", "exact", "confirmed", "conflict", "spatial", "full")
DIR = Path(__file__).resolve().parents[1] / "reports"
DEFAULT = DIR / "paired" / "decisions.csv"


def bit(value):
    if type(value) is not bool:
        raise ValueError("Expected a Boolean verifier output")
    return int(value)


def export(v5, v6, dest):
    first, second = [json.loads(path.read_bytes()) for path in (v5, v6)]
    if (len(first), len(second)) != (688, 128):
        raise ValueError("Unexpected archive size")
    first = [r for r in first if r["split"] == "test" and r["condition"] in TASKS]
    if any(r["condition"] not in EDITS[1:3] for r in second):
        raise ValueError("Unexpected diffusion condition")
    bank = first + second
    ids = {r["id"] for r in bank}
    order = sorted(ids, key=lambda i: hashlib.sha256(f"claim-pairs/1/{i}".encode()).digest())
    index = {i: f"S{j:02d}" for j, i in enumerate(order, 1)}
    table = []
    for r in bank:
        table.append(dict(zip(FIELDS, (
            index[r["id"]], r["condition"], bit(r["detected"]), bit(r["g_pass"]), bit(r["crc_ok"]),
            bit(r["exact_l32"]) if "exact_l32" in r else "",
            bit(r["all_claims_confirmed"]), bit(r["any_claim_contradicted"]),
            bit(r["any_spatial_mismatch"]), bit(r["full_pass"])), strict=True)))
    table.sort(key=lambda r: (r["source"], TASKS.index(r["task"])))
    validate(table)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        out.writeheader()
        out.writerows(table)


def validate(rows):
    ids = {f"S{j:02d}" for j in range(1, 65)}
    target = {(i, c) for i in ids for c in TASKS}
    if len(rows) != len(target) or {(r["source"], r["task"]) for r in rows} != target:
        raise ValueError("Expected all 64 sources exactly once per condition")
    for r in rows:
        if set(r) != set(FIELDS):
            raise ValueError("Changed row schema")
        for k in FIELDS[2:]:
            if k == "exact" and r["task"] in EDITS[1:3]:
                if r[k] != "":
                    raise ValueError("Exact payload unavailable on archived diffusion records")
            elif type(r[k]) is not int or r[k] not in (0, 1):
                raise ValueError("Expected a bit")
        if not r["detected"] and (r["global_pass"] or r["crc"]):
            raise ValueError("Pass without detection")
        if r["full"] != r["global_pass"] * r["crc"] * r["confirmed"]:
            raise ValueError("Inconsistent pass rule")
        if (r["confirmed"] and (r["conflict"] or r["spatial"])) or (
            not r["crc"] and any(r[k] for k in ("exact", "confirmed", "conflict", "spatial"))
        ):
            raise ValueError("Inconsistent claim decision")


def read(path=DEFAULT, reports=DIR):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Bad file header")
        rows = list(reader)
    for r in rows:
        if set(r) != set(FIELDS):
            raise ValueError("Bad column count")
        for k in FIELDS[2:]:
            if r[k] in ("0", "1"):
                r[k] = int(r[k])
    validate(rows)
    # External archives supplied via --reports may still use the original flat layout.
    if (reports / "legacy").is_dir():
        reports = reports / "legacy"
    prior = json.loads((reports / "run_v5_1_forensic/claimbind_v5_summary.json").read_bytes())["test64"]
    later = json.loads((reports / "run_v6_diffusion_sota/claimbind_v6_diffusion_sota_summary.json").read_bytes())["claimbind_test64"]
    names = dict(global_pass="g_pass", full="full_pass", exact="exact_l32",
                 conflict="contradicted", spatial="spatial_mismatch", confirmed="local_confirmed")
    for t in TASKS:
        group = [r for r in rows if r["task"] == t]
        for ref in (prior, later):
            if t not in ref:
                continue
            if len(group) != ref[t]["n"]:
                raise ValueError("Unexpected sample size")
            for k, v in names.items():
                if v in ref[t] and sum(r[k] for r in group) != ref[t][v]:
                    raise ValueError(f"Archive count mismatch for {t}/{v}")
    return rows


def policy(r, name):
    if name == "valid":
        return r["global_pass"] * r["crc"]
    return r[name]


def joint(bank, normal, edits):
    results = {}
    selected = {}
    for level in ("global_pass", "valid", "full"):
        ordinary = {s for s, d in bank.items() if all(policy(d[t], level) for t in normal)}
        selected[level] = {s for s in ordinary if not any(policy(bank[s][t], level) for t in edits)}
        results[level] = len(selected[level])
    g, f = selected["global_pass"], selected["full"]
    results.update(gain=len(f)-len(g), wins=len(f-g), losses=len(g-f), tied_success=len(f & g))
    if len(edits) == 1:
        t, = edits
        extra = [d for d in bank.values() if d[t]["global_pass"] and not d[t]["full"]]
        results.update(extra=len(extra), crc_loss=sum(1 - d[t]["crc"] for d in extra),
                       explicit=sum(d[t]["conflict"] for d in extra),
                       explicit_retained=sum(d[t]["conflict"] and all(d[c]["full"] for c in normal)
                                             for d in extra))
        # The benchmark has no independent edit labels. Each fixed source can be
        # preserved or violated. Compute the sharp net range by adding extrema.
        low = high = moving = 0
        for d in bank.values():
            def utility(level, label):
                return int(all(d[c][level] for c in normal) and d[t][level] == label)
            deltas = [utility("full", y)-utility("global_pass", y) for y in (0, 1)]
            low += min(deltas)
            high += max(deltas)
            moving += int(deltas[0] != deltas[1])
        results.update(unknown_min=low, unknown_max=high, informative=moving)
    return results


def study(rows):
    validate(rows)
    bank = {s: {} for s in sorted({r["source"] for r in rows})}
    for r in rows:
        bank[r["source"]][r["task"]] = r
    out = {}
    for group, normal in (("two", ("Clean", "JPEG25")), ("five", NORMAL)):
        added = [r for r in rows if r["task"] in normal and r["global_pass"] and not r["full"]]
        counts = Counter("crc" if not r["crc"] else "conflict" if r["conflict"] else
                         "spatial" if r["spatial"] else "unresolved" for r in added)
        out[group] = {
            "normal": joint(bank, normal, ()),
            "extra_refusals": dict(n=len(added), sources=len({r["source"] for r in added}),
                                   exact=sum(r["exact"] for r in added), reasons=dict(counts)),
            "attempts": {t: joint(bank, normal, (t,)) for t in EDITS},
            "all_four": joint(bank, normal, EDITS),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", nargs=2, type=Path, metavar=("V5", "V6"))
    parser.add_argument("--rows", type=Path, default=DEFAULT)
    parser.add_argument("--reports", type=Path, default=DIR)
    args = parser.parse_args()
    if args.archives:
        export(*args.archives, args.rows)
    print(json.dumps(study(read(args.rows, args.reports)), indent=2))
