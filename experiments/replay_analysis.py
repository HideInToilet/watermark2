"""Recompute the archive, replay and fixed-category verification comparisons."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math

from claimbind.object_rank import accepts
from experiments import claim_pairs, claim_visual

DIR = claim_pairs.DEFAULT.parent
SOURCE = DIR / "replay.csv"
NORMAL = claim_pairs.NORMAL
DIFF = claim_visual.DIFFUSION
MODES = ("old_full", "replay", "multi_scale", "top3", "top3_exact")
BITS = ("old_det", "old_g", "old_crc", "old_full", "detected", "crc")
FIELDS = ("source", "task", *BITS[:5], "rho", "crc", "flips", "details")
TEST = (*claim_pairs.TASKS, "ObjectRecolor")


def read_details(data):
    details = json.loads(data)
    if type(details) is not list or len(details) > 2:
        raise ValueError("Expected at most two claims")
    result = []
    for kind, status, pos, exact, extra in details:
        if kind not in ("color", "presence", "count"):
            raise ValueError("Bad kind")
        if status not in ("CONFIRMED", "CONTRADICTED", "INCONCLUSIVE", "SPATIAL_MISMATCH"):
            raise ValueError("Bad status")
        if extra not in (0, 1) or (extra == 1 and kind != "color"):
            raise ValueError("Bad scale check")
        if kind == "count":
            if pos is not None or type(exact) is not bool:
                raise ValueError("Malformed count")
        else:
            if exact is not None or (pos is not None and (type(pos) is not int or not 1 <= pos <= 81)):
                raise ValueError("Malformed object")
            if pos is None and (status == "CONFIRMED" or extra):
                raise ValueError("Missing confirmed box")
        result.append(dict(kind=kind, status=status, rank=pos, exact_count=exact, extra=extra))
    return result


def decode(row, tau):
    if tuple(row) != FIELDS or any(row[k] not in ("0", "1") for k in BITS):
        raise ValueError("Invalid row")
    r = {**row, **{k:int(row[k]) for k in BITS}}
    r["flips"] = int(r["flips"])
    r["rho"] = float(r["rho"]) if r["rho"] else None
    # The carrier returns a ratio estimator, which can exceed one in finite samples.
    if ((r["rho"] is not None and not math.isfinite(r["rho"]))
            or (r["detected"] and r["rho"] is None)):
        raise ValueError("Missing or nonfinite score")
    if not (r["old_full"] <= r["old_g"] <= r["old_det"] and r["old_full"] <= r["old_crc"]):
        raise ValueError("Inconsistent archive")
    items = read_details(r["details"])
    if items and not (r["detected"] and r["crc"]):
        raise ValueError("Unexpected decoded claims")
    r["details"] = items
    cut = round(tau, 4) if r["task"] in DIFF else tau
    r["global_pass"] = int(r["detected"] and r["rho"] >= cut)
    covered = r["global_pass"] and r["crc"] and bool(items)
    r["replay"] = int(covered and all(x["status"] == "CONFIRMED" for x in items))
    r["multi_scale"] = int(covered and all(x["status"] == "CONFIRMED" or x["extra"] for x in items))
    r["top3"] = int(r["replay"] and accepts(items))
    r["top3_exact"] = int(r["replay"] and accepts(items, exact=True))
    return r


def validate(rows):
    if len(rows) != 816 or len({(r["source"], r["task"]) for r in rows}) != 816:
        raise ValueError("Expected distinct archived queries")
    sources = {f"S{i:02d}" for i in range(1, 65)}
    cal = {f"C{i:02d}" for i in range(1, 33)}
    for t in (*TEST, "RepromptSD21", "BlackBoxImprint"):
        seen = {r["source"] for r in rows if r["task"] == t}
        n = {"RepromptSD21": 32, "BlackBoxImprint": 16}.get(t, 64)
        expected_cal = cal if t in NORMAL[:4] else set()
        if (seen - sources != expected_cal or len(seen & sources) != n):
            raise ValueError("Source set mismatch")
    if any(not (r["top3_exact"] <= r["top3"] <= r["replay"] <= r["multi_scale"] <= r["global_pass"])
           for r in rows):
        raise ValueError("Non-nested check")
    old = {(r["source"], r["task"]): r for r in rows}
    for a in claim_pairs.read():
        z = old[a["source"], a["task"]]
        if (z["old_det"], z["old_g"], z["old_crc"], z["old_full"]) != (
                a["detected"], a["global_pass"], a["crc"], a["full"]):
            raise ValueError("Paired archive disagreement")


def load(path=SOURCE):
    meta = json.loads(path.with_name("replay_protocol.json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["observations"]:
        raise ValueError("Replay CSV checksum changed")
    with path.open(encoding="utf-8", newline="") as f:
        rows = [decode(x, meta["replay_threshold"]) for x in csv.DictReader(f)]
    validate(rows)
    vals = sorted(r["rho"] for r in rows if r["source"].startswith("C") and r["rho"] is not None)
    q = .02*(len(vals)-1)
    k = int(q)
    tau = max(.35, vals[k] + (q-k)*(vals[k+1]-vals[k]))
    if abs(tau - meta["replay_threshold"]) > 1.e-12:
        raise ValueError("Threshold differs from the fixed calibration rule")
    return rows


def analyze(rows):
    validate(rows)
    test = [r for r in rows if r["source"].startswith("S")]
    reviews = claim_visual.read_review(DIR / "visual.csv")
    output = dict(matches={}, test={}, diagnostic={}, visual={})
    for before, after in zip(("old_det", "old_g", "old_crc", "old_full"),
                             ("detected", "global_pass", "crc", "replay"), strict=True):
        paired = Counter(f"{r[before]}{r[after]}" for r in rows)
        output["matches"][after] = dict(cells=dict(paired), n=len(rows),
                                       changed=[[r["source"], r["task"], r["flips"]] for r in rows
                                                if r[before] != r[after]])
    for task in (*TEST, "RepromptSD21", "BlackBoxImprint"):
        group = [r for r in test if r["task"] == task]
        output["test"][task] = dict(n=len(group), **{mode:sum(r[mode] for r in group)
                                                      for mode in ("global_pass", *MODES)})
    details = [x for r in rows for x in r["details"]]
    output["diagnostic"] = dict(claims=len(details), crops=sum(x["rank"] is not None for x in details),
                                counts=sum(x["kind"] == "count" for x in details),
                                scale_recoveries=sum(x["status"] != "CONFIRMED" and x["extra"] for x in details))
    for mode in MODES:
        data = [dict(source=r["source"], task=r["task"], global_pass=r["old_g" if mode=="old_full" else "global_pass"],
                     full=r[mode]) for r in test if r["task"] in claim_pairs.TASKS]
        sample = claim_visual.study(data, reviews)
        counts = dict(original=sample["original"])
        for t in DIFF:
            counts[t] = {k:sample[t][k] for k in ("strict", "joint")}
        counts["five"] = sum(z["five"] for z in sample["original"].values())
        output["visual"][mode] = counts
    return output


if __name__ == "__main__":
    print(json.dumps(analyze(load()), sort_keys=True, indent=2))
