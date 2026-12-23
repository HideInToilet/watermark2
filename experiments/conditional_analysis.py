"""Recount paired payloads and correct complete reads without running a neural network."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from experiments import intent_analysis as a
from experiments.intent_analysis import check

HOME = Path(__file__).resolve().parents[1] / "reports/conditional22"
METHODS = ("original", "conditional", "pooled")
SCORES = ("crc", "readable", "exact")
BITS = ("detected", "global_pass", *[f"{m}_{k}" for m in METHODS for k in SCORES])
FIELDS = ("i", "group", "tag", "task", "image", *BITS)
REPS = 20000
SEED = 20261222


def read(stage, reference):
    rows = a.csv_rows(HOME / f"{stage}.csv", FIELDS)
    out = {}
    for row in rows:
        i, t = int(row["i"]), row["task"]
        check((i, t) in reference and (i, t) not in out, "Missing or duplicate case")
        base = reference[i, t]
        check(
            i // 20 == int(row["group"]) == base["group"]
            and row["tag"] == base["tag"]
            and row["image"] == base["image"],
            "Wrong pair",
        )
        check(all(row[k] in ("0", "1") for k in BITS), "Expected binary observations")
        q = {k: int(row[k]) for k in BITS}
        check(all(q[k] == base[k] for k in ("detected", "global_pass")), "Original decision drift")
        check(all(q[f"original_{k}"] == base[k] for k in SCORES), "Original payload changed")
        for m in METHODS:
            check(
                q[f"{m}_exact"] <= q[f"{m}_readable"] <= q[f"{m}_crc"] <= q["detected"],
                "Invalid decoded state",
            )
        out[i, t] = q
    check(set(out) == set(reference), "Incomplete study")
    return out


def localization(stage, readings, reference):
    data = json.loads((HOME / f"localization_{stage}.json").read_bytes())
    meta = json.loads((HOME / "protocol.json").read_bytes())
    stamp = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check(data["stamp"] == stamp and data["study"] == stage, "Wrong protocol or study")
    check(
        data["source"] == a.sha(HOME.parents[1] / "experiments/region/check_misreads.py"),
        "Wrong diagnostic",
    )
    check(data["transport"] == a.sha(HOME / f"{stage}.csv"), "Different transport")
    expected = {
        (i, t, m)
        for (i, t), q in readings.items()
        for m in METHODS
        if q[f"{m}_readable"] and not q[f"{m}_exact"]
    }
    checked = {}
    for r in data["decisions"]:
        i, t, m = r["i"], r["task"], r["method"]
        check(
            (i, t, m) in expected
            and (i, t, m) not in checked
            and r["image"] == reference[i, t]["image"],
            "Unexpected diagnosis",
        )
        check(1 <= len(r["checks"]) <= 2, "Missing claims")
        for item in r["checks"]:
            scores = item["scores"]
            if item["kind"] == "count":
                check(scores is None and item["possible"], "Detector cannot rule out counts")
            else:
                check(
                    item["kind"] in ("presence", "color") and all(0 <= x <= 1 for x in scores),
                    "Invalid localization",
                )
                check(
                    any(v >= data["limit"] for v in scores) == item["possible"],
                    "Wrong localization gate",
                )
        checked[i, t, m] = all(z["possible"] for z in r["checks"])
    check(set(checked) == expected, "Missing readout diagnosis")
    return checked


def decisions(stage, data, prior, support=None):
    """Join only a known pixel and declaration pair, otherwise require a separate frozen inspector read."""
    out = {}
    verified = json.loads((HOME / f"verified_{stage}.json").read_bytes())
    meta = json.loads((HOME / "protocol.json").read_bytes())
    stamp = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check(verified["stamp"] == stamp and verified["study"] == stage, "Wrong application")
    check(verified["transport"] == a.sha(HOME / f"{stage}.csv"), "Different observation file")
    check(
        verified["source"] == a.sha(HOME.parents[1] / "experiments/region/verify_transport.py"),
        "Different check",
    )
    check(verified["device"] == "cpu", "Different evaluator device")
    cache = {(r["i"], r["task"], r["method"]): r for r in verified["decisions"]}
    check(len(cache) == len(verified["decisions"]), "Duplicate inspection")
    for (i, t), r in data.items():
        v = prior[i, t]
        for m in METHODS:
            key = i, t, m
            if not r[m + "_readable"]:
                out[key] = 0
            elif r[m + "_exact"] and support is not None and (i, t) in support:
                q = support[i, t]
                check(q["image"] == v["image"], "Unmatched observation")
                out[key] = int(q["consistent"] and r["global_pass"])
            elif support is None and v["exact"] and r[m + "_exact"]:
                out[key] = v["full"]
            else:
                check(key in cache, "Missing inspection")
                implied = cache.pop(key)
                check(implied["image"] == v["image"], "Changed image")
                statuses = implied["statuses"]
                check(
                    1 <= len(statuses) <= 2
                    and set(statuses) <= set(a.DIRECTIONS + ("SPATIAL_MISMATCH",)),
                    "Invalid objects",
                )
                check(implied["relation"] in ("NA", *a.DIRECTIONS), "Wrong direction")
                local = all(x == "CONFIRMED" for x in statuses) and implied["relation"] in (
                    "CONFIRMED",
                    "NA",
                )
                check(
                    implied["consistent"] == local
                    and implied["full"] == bool(local and r["global_pass"]),
                    "Invalid full decision",
                )
                out[key] = int(implied["full"])
            if m == "original":
                check(out[key] == v["full"], "Archived decision drifted")
    check(not cache, "Unexpected inspections")
    return out


def final_counts(data, full, ids, tasks):
    out = {}
    for m in METHODS:
        rows = {t: sum(full[i, t, m] for i in ids) for t in tasks}
        wrong = {t: sum(full[i, t, m] and not data[i, t][m + "_exact"] for i in ids) for t in tasks}
        safe = {i: all(full[i, t, m] and data[i, t][m + "_exact"] for t in a.ORDINARY) for i in ids}
        out[m] = dict(
            accepted=rows,
            wrong_accepted=wrong,
            five_complete=sum(safe.values()),
            joint=sum(safe[i] and not full[i, "RepromptSD21", m] for i in ids),
        )
    return out


def paired(first, second, *, inference):
    ids = sorted(first)
    check(len(ids) > 0 and first.keys() == second.keys(), "Expected paired observations")
    both = sum(bool(first[i]) and bool(second[i]) for i in ids)
    gain = sum(not first[i] and bool(second[i]) for i in ids)
    loss = sum(bool(first[i]) and not second[i] for i in ids)
    groups = sorted({i // 20 for i in ids})
    effects = []
    for g in groups:
        where = [i for i in ids if i // 20 == g]
        effects.append([len(where), sum(int(second[i]) - int(first[i]) for i in where)])
    out = dict(
        n=len(ids),
        reference=both + loss,
        candidate=both + gain,
        both=both,
        gained=gain,
        lost=loss,
        delta=(gain - loss) / len(ids),
        groups=len(groups),
        sizes_and_deltas=effects,
    )
    if inference:
        counts = Counter({0: 1})
        for n, d in effects:
            changed = Counter()
            for h, v in counts.items():
                changed[h - d] += v
                changed[h + d] += v
            counts = changed
        out["two_sided_group_sign"] = sum(
            w for h, w in counts.items() if abs(h) >= abs(gain - loss)
        ) / 2 ** len(groups)
        sample = np.random.default_rng(SEED).integers(0, len(groups), size=(REPS, len(groups)))
        mass = np.asarray(effects)[sample].sum(1)
        out["percentile_95"] = np.quantile(mass[:, 1] / mass[:, 0], [0.025, 0.975]).tolist()
    return out


def describe(data, ids, tasks, support=None):
    rows = {}
    for task in tasks:
        selected = [data[i, task] for i in ids]
        counts = {name: sum(r[name] for r in selected) for name in BITS}
        for m in METHODS:
            counts[m + "_wrong_readable"] = counts[m + "_readable"] - counts[m + "_exact"]
        rows[task] = counts

    def metrics(m):
        def hit(i, t):
            return data[i, t][m + "_exact"]

        result = dict(
            jpeg25={i: hit(i, "JPEG25") for i in ids},
            all_correct={i: all(hit(i, t) for t in a.ORDINARY) for i in ids},
        )
        if support is not None:
            result["all_complete"] = {
                i: all(
                    hit(i, t) and data[i, t]["global_pass"] and support[i, t]["consistent"]
                    for t in a.ORDINARY
                )
                for i in ids
            }
        return result

    base = metrics("original")
    changes = {
        m: {
            k: paired(base[k], v, inference=(m == "conditional" and k == "jpeg25" and len(ids) == a.N))
            for k, v in metrics(m).items()
        }
        for m in METHODS[1:]
    }
    return dict(n=len(ids), counts=rows, paired=changes)


def analyze():
    old, support = a.read()
    data = read("original", old)
    checks = localization("original", data, old)
    for k, r in old.items():
        if k[1] in a.ORDINARY or k[1] == "RepromptSD21":
            check(r["image"] == support[k]["image"], "Changed visual input")
            if r["exact"]:
                check(r["consistent"] == support[k]["consistent"], "Changed visual decision")
    result = describe(data, list(range(a.N)), a.TASKS, support)
    result["bootstrap"] = dict(seed=SEED, samples=REPS)
    result["checks"] = [
        dict(i=i, task=t, method=m, global_pass=data[i, t]["global_pass"], possible=v)
        for (i, t, m), v in sorted(checks.items())
    ]
    full = decisions("original", data, old, support)
    result["final"] = final_counts(data, full, range(a.N), a.TASKS)
    for m in METHODS[1:]:
        check(
            result["final"][m]["five_complete"] == result["paired"][m]["all_complete"]["candidate"],
            "Different retention",
        )
    result["tags"] = {
        k: describe(data, [i for i, c in enumerate(a.TAGS) if c == k], a.TASKS, support)["paired"]
        for k in a.CATEGORIES
    }
    return result


def summary(result):
    """Render the paired headline counts. A full acceptance can still contain a wrong payload."""
    def column(method):
        scores = result["counts"]
        outcomes = result["final"][method]
        clean = outcomes["accepted"]["Clean"] - outcomes["wrong_accepted"]["Clean"]
        return (
            scores["Clean"][method + "_exact"],
            clean,
            scores["JPEG25"][method + "_exact"],
            outcomes["five_complete"],
            outcomes["joint"],
        )

    labels = (
        "原图读回正确",
        "原图读回正确且完整通过",
        "JPEG 质量 25 时读回正确",
        "五种正常条件下均读回正确且完整通过",
        "再要求同一来源的提示词改写图未通过",
    )
    lines = ["| 评价条件 | 原读出 | 条件幅值读出 |", "|---|---:|---:|"]
    for label, original, conditional in zip(labels, column("original"), column("conditional"), strict=True):
        lines.append(f"| {label} | {original} | {conditional} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true", help="Show the five paired counts in the README.")
    args = parser.parse_args()
    result = analyze()
    if args.summary:
        print(f"GenEval · 每行 {result['n']} 个来源")
        print(summary(result))
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
