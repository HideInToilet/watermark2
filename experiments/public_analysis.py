"""Accuracy with fixed published labels and whole-photo resampling."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

HOME = Path(__file__).resolve().parents[1] / "reports" / "public_checks"
SPECS = {
    "random": (3000, 1500, 500), "popular": (3000, 1500, 500),
    "adversarial": (3000, 1500, 500), "direct": (198, 113, 194), "side": (176, 85, 175),
}
COLUMNS = ("split", "id", "image", "label", "status1", "status2", "rank1", "rank2", "relation", "whole")
VERDICTS = ("CONFIRMED", "CONTRADICTED", "INCONCLUSIVE")
SEED = 20261221
REPEATS = 20000


def decode(r):
    if (tuple(r) != COLUMNS or r["split"] not in SPECS or r["label"] not in ("0", "1")
            or not re.fullmatch("[a-f0-9]{64}", r["image"])):
        raise ValueError("Malformed visual probe")
    spatial = r["split"] in ("direct", "side")
    if spatial:
        if r["whole"] != "" or r["relation"] not in VERDICTS:
            raise ValueError("Invalid direction")
    elif (r["whole"] not in ("0", "1") or r["relation"] != "NA" or r["status2"] or r["rank2"]):
        raise ValueError("Expected a single object check")
    objects = True
    ranked = True
    for j in ("12" if spatial else "1"):
        status, rank = r["status"+j], r["rank"+j]
        if status not in VERDICTS or (rank and not 1 <= int(rank) <= 81):
            raise ValueError("Invalid object check")
        if not rank and status == "CONFIRMED":
            raise ValueError("Missing box")
        objects &= status == "CONFIRMED"
        ranked &= bool(rank) and int(rank) <= 3
    pred = dict(objects=objects, top3=objects and ranked)
    if spatial:
        pred["geometry"] = objects and r["relation"] == "CONFIRMED"
        pred["combined"] = pred["geometry"] and ranked
    else:
        pred["whole"] = r["whole"] == "1"
    return dict(split=r["split"], id=int(r["id"]), image=r["image"], y=int(r["label"]),
                direction=r["relation"], pred=pred)


def load(path=HOME/"observations.csv"):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [decode(r) for r in csv.DictReader(f)]
    for split, expected in SPECS.items():
        part = [r for r in rows if r["split"] == split]
        ids = {r["id"] for r in part}
        if (len(part), sum(r["y"] for r in part), len({r["image"] for r in part})) != expected:
            raise ValueError("Invalid split totals")
        if len(ids) != len(part) or min(ids) < 1 or max(ids) > (2195 if split in ("direct", "side") else 3000):
            raise ValueError("Missing, duplicate or unexpected question")
        if split not in ("direct", "side"):
            sizes = Counter((r["image"], r["y"]) for r in part)
            if len(sizes) != 1000 or set(sizes.values()) != {3}:
                raise ValueError("Broken six-question photo group")
    if len({r["image"] for r in rows}) != 860:
        raise ValueError("Unexpected overlap of the photo sets")
    return rows


def exact(groups):
    """Two-sided tail under exchangeable verifier labels within whole photos."""
    nonzero = [int(abs(x)) for x in groups if x]
    if not nonzero:
        return 1.
    common = math.gcd(*nonzero)
    target = abs(int(sum(groups)))//common
    hist = {0:1}
    for value in nonzero:
        inc = value//common
        nxt = Counter()
        for score, n in hist.items():
            nxt[score+inc] += n
            nxt[score-inc] += n
        hist = nxt
    return sum(n for k,n in hist.items() if abs(k) >= target)/(1 << len(nonzero))


def accuracy(y, p):
    tp = int((y*p).sum())
    fp = int(((1-y)*p).sum())
    pos = int(y.sum())
    neg = len(y)-pos
    tn, fn = neg-fp, pos-tp
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, positives=pos, negatives=neg,
                sensitivity=tp/pos, false_positive=fp/neg,
                precision=tp/(tp+fp) if tp+fp else None,
                f1=2*tp/(pos+tp+fp), accuracy=(tp+tn)/len(y),
                balanced=.5*(tp/pos+tn/neg))


def delta(grouped):
    """Photo rows are positives, negatives, change in true positives, change in false positives."""
    g = np.asarray(grouped, dtype=np.int64)
    pos, neg, dtp, dfp = map(int, g.sum(0))
    if not (pos and neg):
        raise ValueError("Both types of probe are required")
    rng = np.random.default_rng(SEED)
    joint = []
    for j in range(0, REPEATS, 400):
        sample = rng.integers(0, len(g), size=(min(REPEATS-j,400), len(g)))
        a,b,c,d = g[sample].sum(1).T
        if min(a.min(), b.min()) <= 0:
            raise ValueError("Resample without one class")
        joint.append(.5*(c/a-d/b))
    low, high = np.quantile(np.concatenate(joint), (.025, .975))
    return dict(change=.5*(dtp/pos-dfp/neg), ci95=[float(low), float(high)],
                true_positive_change=dtp, false_positive_change=dfp,
                photos=len(g), p=exact((neg*g[:,2]-pos*g[:,3]).tolist()))


def compare(y, new, base, groups):
    result = np.zeros((int(groups.max())+1, 4), dtype=np.int64)
    d = new-base
    np.add.at(result, groups, np.column_stack((y, 1-y, y*d, (1-y)*d)))
    return delta(result)


def study(rows):
    out = {}
    for split in SPECS:
        samples = [r for r in rows if r["split"] == split]
        _, group = np.unique([r["image"] for r in samples], return_inverse=True)
        y = np.array([r["y"] for r in samples], dtype=np.int64)
        pred = {m:np.array([int(r["pred"][m]) for r in samples], dtype=np.int64)
                for m in samples[0]["pred"]}
        entry = {"checks":{m:accuracy(y, p) for m, p in pred.items()}}
        compare_to = {"top3":"objects"}
        if "geometry" in pred:
            compare_to.update(geometry="objects", combined="geometry")
            entry["directions_when_objects_confirmed"] = {
                str(a):dict(Counter(r["direction"] for r in samples if r["y"] == a and r["pred"]["objects"]))
                for a in (0,1)}
        entry["paired"] = {m:compare(y, pred[m], pred[before], group) for m, before in compare_to.items()}
        out[split] = entry
    primary = [out["adversarial"]["paired"]["top3"], out["direct"]["paired"]["geometry"]]
    first, second = sorted(primary, key=lambda r:r["p"])
    first["holm"] = min(2*first["p"], 1.)
    second["holm"] = max(first["holm"], second["p"])
    return out


if __name__ == "__main__":
    print(json.dumps(study(load()), sort_keys=True, indent=2))
