"""Reproduce the GenEval declaration study from anonymized decisions only."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from claimbind.relation_verify import INVERSE, directions

HOME = Path(__file__).resolve().parents[1] / "reports" / "intent"
ORDINARY = ("Clean", "JPEG90", "JPEG25", "Blur3", "Resize0.75")
TASKS = ORDINARY + ("RepromptSD21", "Natural", "Unsigned", "WrongKey")
SUPPORT = ("draft", *ORDINARY, "Unsigned", "RepromptSD21", "new_target")
N = 553
CATEGORIES = {
    "single_object": 80,
    "two_object": 99,
    "counting": 80,
    "colors": 94,
    "position": 100,
    "color_attr": 100,
}
TAGS = tuple(k for k, n in CATEGORIES.items() for _ in range(n))
BASE = (
    "detected",
    "crc",
    "readable",
    "exact",
    "global_pass",
    "objects",
    "consistent",
    "full",
    "full_exact",
)
EXTRA = ("ranked", "ranked_exact")
DIRECTIONS = ("CONFIRMED", "CONTRADICTED", "INCONCLUSIVE")
FIELDS = (
    "i",
    "group",
    "tag",
    "task",
    "image",
    "detected",
    "crc",
    "readable",
    "exact",
    "global_pass",
    "objects",
    "relation",
    "consistent",
    "full",
    "full_exact",
)
RAW = (
    "i",
    "group",
    "tag",
    "task",
    "image",
    "reuse",
    "objects",
    "consistent",
    "relation",
    "status1",
    "status2",
    "boxes",
)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def csv_rows(file, fields):
    with file.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        check(tuple(reader.fieldnames) == fields, "Unexpected columns")
        out = list(reader)
    check(all(set(r) == set(fields) for r in out), "Invalid values")
    return out


def decode(row, bits, known=False):
    r = dict(row)
    i = int(r["i"])
    t = r["task"]
    expected = (i + N // 2) % N if known and t == "new_target" else i
    check(0 <= i < N and r["tag"] == TAGS[expected] and int(r["group"]) == i // 20, "Invalid source")
    check(re.fullmatch(r"[0-9a-f]{64}", r["image"]), "Invalid RGB identity")
    r.update(i=i, group=int(r["group"]))
    for k in bits:
        check(r[k] in ("0", "1"), "Expected a bit")
        r[k] = int(r[k])
    check(
        r["consistent"] == int(r["objects"] and r["relation"] in ("CONFIRMED", "NA")),
        "Wrong direction gate",
    )
    if known:
        check(r["relation"] in (DIRECTIONS if r["tag"] == "position" else ("NA",)), "Unmatched relation")
        count = 2 if r["tag"] in ("position", "color_attr", "two_object") else 1
        check((r["status2"] != "") == bool(count - 1), "Incorrect number of objects")
        sts = [r["status1"], r["status2"]][:count]
        check(set(sts) <= set((*DIRECTIONS, "SPATIAL_MISMATCH")), "Bad object status")
        check(r["objects"] == int(all(s == "CONFIRMED" for s in sts)), "Objects inconsistent")
        r["boxes"] = int(r["boxes"])
        check(0 <= r["boxes"] <= count, "Invalid box count")
        return r
    check(
        r["readable"] <= r["crc"] <= r["detected"] and r["exact"] <= r["readable"], "Invalid transport"
    )
    check(r["global_pass"] <= r["detected"] and r["objects"] <= r["readable"], "Inconsistent gates")
    check(
        r["relation"] in (("NA", *DIRECTIONS) if r["readable"] else ("UNREAD",)),
        "Invalid direction status",
    )
    check(
        r["full"] == r["consistent"] * r["global_pass"] and r["full_exact"] == r["full"] * r["exact"],
        "Incorrect decision",
    )
    if "ranks" in r:
        ranks = json.loads(r["ranks"])
        check(
            isinstance(ranks, list) and len(ranks) <= 2 and bool(ranks) == bool(r["readable"]),
            "Missing ranks",
        )
        check(all(k is None or type(k) is int and 1 <= k <= 81 for k in ranks), "Invalid rank")
        if r["exact"]:
            size = 2 if r["tag"] in ("position", "color_attr", "two_object") else 1
            check(len(ranks) == size, "Rank count wrong")
            if r["full"] and r["tag"] != "counting":
                check(all(k is not None for k in ranks), "Missing localization")
            check(
                r["ranked"] == int(r["full"] and all(k is None or k <= 3 for k in ranks)),
                "Wrong rank gate",
            )
        check(
            r["ranked"] <= r["full"] and r["ranked_exact"] == r["ranked"] * r["exact"],
            "Inconsistent rank",
        )
    return r


def table(rows, tasks):
    mapping = {(r["i"], r["task"]): r for r in rows}
    expected = {(i, t) for i in range(N) for t in tasks}
    check(
        len(mapping) == len(rows) and set(mapping) == expected,
        "Incomplete, invalid or duplicated observations",
    )
    return mapping


def recount(data, metrics):
    ans = {}
    for tag in ("all", *CATEGORIES):
        ids = [i for i, c in enumerate(TAGS) if tag == "all" or tag == c]
        z = {"n": len(ids)}
        for t in TASKS:
            subset = [data[i, t] for i in ids]
            z[t] = {k: sum(x[k] for x in subset) for k in metrics}
            z[t]["directions"] = dict(Counter(x["relation"] for x in subset))
        for k in ("global_pass", "exact", "full", "full_exact", *EXTRA):
            if k not in metrics:
                continue
            kept = [i for i in ids if all(data[i, t][k] for t in ORDINARY)]
            z["retain_" + k] = len(kept)
            if k != "exact":
                test = k.removesuffix("_exact")
                z["joint_" + k] = sum(1 - data[i, "RepromptSD21"][test] for i in kept)
        ans[tag] = z
    return ans


def read(root=HOME):
    result = {}
    for mode in ("base", "rank"):
        fields = FIELDS if mode == "base" else FIELDS + ("ranks", *EXTRA)
        bits = BASE if mode == "base" else BASE + EXTRA
        path = root / (mode + ".csv")
        data = table([decode(r, bits) for r in csv_rows(path, fields)], TASKS)
        meta = json.loads((root / (mode + ".json")).read_bytes())
        check(
            sha(path) == meta["data"] and sha(root / "protocol.json") == meta["protocol"],
            "Changed input",
        )
        check(recount(data, bits) == meta["results"], "Cannot reproduce saved counts")
        result[mode] = data
    blind = result["rank"]
    for k, v in result["base"].items():
        check(all(v[key] == blind[k][key] for key in FIELDS), "Ranking changed primary results")
    for i in range(N):
        check(blind[i, "WrongKey"]["image"] == blind[i, "Clean"]["image"], "Wrong-key input mismatch")
    obs = csv_rows(root / "grounding.csv", RAW)
    visual = table([decode(r, ("reuse", "objects", "consistent"), True) for r in obs], SUPPORT)
    for (i, t), v in visual.items():
        if t == "draft":
            check(v["reuse"] == 0, "Unexpected draft reuse")
            continue
        q = blind[i, "RepromptSD21" if t == "new_target" else t]
        check(q["image"] == v["image"], "Changed observed pixels")
        if t != "new_target":
            check(v["reuse"] == q["exact"], "Retrieval mismatch")
        if v["reuse"]:
            check(
                all(q[k] == v[k] for k in ("objects", "consistent", "relation")), "Reused read changed"
            )
    return blind, visual


def inspect_boxes(records, visual):
    check(
        len(records) == 100
        and {r["i"] for r in records} == {i for i in range(N) if TAGS[i] == "position"},
        "Missing position questions",
    )
    counts = Counter()
    for r in records:
        v = visual[r["i"], "Clean"]
        a, b = r["boxes"]
        check(
            v["image"] == r["image"] and v["boxes"] == sum(x is not None for x in (a, b)),
            "Unmatched boxes",
        )
        rel = r["direction"]
        check(rel in ("left of", "right of", "above", "below"), "Invalid direction")
        observed = "INCONCLUSIVE"
        if a is not None and b is not None:
            axes = directions(a, b)
            observed = (
                "CONFIRMED" if rel in axes else "CONTRADICTED" if INVERSE[rel] in axes else observed
            )
            area = lambda x: (x[2] - x[0]) * (x[3] - x[1])
            overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                0, min(a[3], b[3]) - max(a[1], b[1])
            )
            counts["two_boxes"] += 1
            counts["iou_over_half"] += int(overlap > 0.5 * (area(a) + area(b) - overlap))
        check(observed == v["relation"], "Geometry does not match the decision")
        counts[observed] += 1
    return dict(counts)


def analyze(blind, visual, records):
    out = {"localization": inspect_boxes(records, visual)}
    for tag in ("all", *CATEGORIES):
        ids = [i for i, v in enumerate(TAGS) if tag == "all" or v == tag]
        obs = {}
        for t in SUPPORT:
            subset = [x for x in visual.values() if x["task"] == t and (tag == "all" or x["tag"] == tag)]
            obs[t] = dict(
                n=len(subset),
                objects=sum(x["objects"] for x in subset),
                support=sum(x["consistent"] for x in subset),
            )
        transitions = Counter(
            (visual[i, "draft"]["consistent"], visual[i, "Clean"]["consistent"]) for i in ids
        )
        obs["draft_to_release"] = {
            "lost": transitions[1, 0],
            "gained": transitions[0, 1],
            "both": transitions[1, 1],
        }
        for name, conditions in (("clean", ("Clean",)), ("five", ORDINARY)):
            current = ids
            layer = {"n": len(ids)}
            for gate in ("detected", "crc", "exact", "global_pass", "objects", "consistent"):
                current = [i for i in current if all(blind[i, t][gate] for t in conditions)]
                layer[gate] = len(current)
            check(
                len(current) == sum(all(blind[i, t]["full_exact"] for t in conditions) for i in ids),
                "Wrong final count",
            )
            obs[name + "_stages"] = layer
            obs[name + "_known_visual"] = sum(
                all(visual[i, t]["consistent"] for t in conditions) for i in ids
            )
        obs["five_known_with_global"] = sum(
            all(visual[i, t]["consistent"] and blind[i, t]["global_pass"] for t in ORDINARY) for i in ids
        )
        obs["retained_without_jpeg25"] = sum(
            all(blind[i, t]["full_exact"] for t in ORDINARY if t != "JPEG25") for i in ids
        )
        out[tag] = obs
    return out


def verify(root=HOME):
    blind, visual = read(root)
    return analyze(blind, visual, json.loads((root / "boxes.json").read_bytes()))


if __name__ == "__main__":
    result = verify()
    print(json.dumps(result, indent=2, sort_keys=True))
