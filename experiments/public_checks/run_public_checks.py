"""Blind visual-component checks on published POPE and VSR probes."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import time

from PIL import Image

import pope_data as pope
import vsr_data as vsr
from claimbind import object_rank, relation32 as code, relation_verify, verifier, verifier_v5
from claimbind.schema import Claim

ROOT = Path(os.environ.get("ROOT", "."))
CACHE = ROOT/"cache"/"public_checks"
OUT = ROOT/"outputs"/"public_checks"
PROTOCOL = OUT/"protocol.json"
N = 8
TYPES = ("pope", "vsr")
RANK_PROBE = ("random", "popular", "adversarial", "direct", "side")
COLS = ("split", "id", "image", "label", "status1", "status2", "rank1", "rank2", "relation", "whole")


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, allow_nan=False, indent=2)+"\n")
    tmp.replace(path)


def statement(objects, relation="none"):
    s = code.Statement(tuple(Claim(o, "presence", None) for o in objects), relation).canonical()
    if code.unpack(code.pack(s)) != s:
        raise ValueError("Declaration failed round trip")
    return code.rank(s)


def dataset():
    base = ROOT/"inputs"
    bank, labels, images = {}, [], {}
    data = pope.read(base/"pope")
    spatial, _ = vsr.read(base/"vsr")

    def add(source, split, i, name, rank, label):
        fn = base/source/"images"/name
        if fn not in images:
            images[fn] = pope.sha(fn)
        uid = digest((source, images[fn], rank))
        bank[uid] = (source, fn, images[fn], rank)
        labels.append((split, i, uid, int(label)))

    for split, idx, name, obj, label in data:
        add("pope", split, idx, name, statement([obj]), label)
    for split, idx, name, a, b, rel, label in spatial:
        add("vsr", split, idx, name, statement([a, b], rel), label)
    counts = [len({sha for fn, sha in images.items() if fn.parent.parent.name == k}) for k in TYPES]
    if len(images) != 863 or counts != [500, 363] or len(labels) != 9374:
        raise ValueError("Incomplete photo controls")
    return sorted(bank.items()), labels


def seal(bank, labels, create):
    sources = [__file__, pope.__file__, vsr.__file__, code.__file__, object_rank.__file__,
               relation_verify.__file__, verifier.__file__, verifier_v5.__file__]
    data = dict(
        pope_revision=pope.REVISION, vsr_revision=vsr.REVISION, files={**pope.DIGEST, "vsr": vsr.DIGEST},
        scripts={Path(p).name: pope.sha(p) for p in sources},
        labels=digest(labels), universe=digest([k for k, _ in bank]), observations=len(labels),
        unique=len(bank), photos=len({item[2] for _, item in bank}), batch=N,
        protocol="Full RGB at original resolution, public test questions, no image changes or carrier.",
        confirmation="ClaimBind v5 image check. Counts or color never substituted for presence.",
        primary_pope="adversarial split: paired balanced accuracy, top three versus original",
        primary_vsr="four exact directions: paired balanced accuracy, geometry versus objects alone",
        others="random and popular POPE, VSR side phrasing, whole-image BLIP-2, ranked spatial check",
        stats="Resample photos within each split 20000 times for percentile intervals. Seed 20261221.",
        tests="Two-sided exact paired sign randomization by image. Holm correction across two primary contrasts.",
        positive="CONFIRMED only. Inconclusive or missing evidence counts as no.",
        rank_limit=object_rank.LIMIT, splits=list(RANK_PROBE),
    )
    if create:
        OUT.mkdir(parents=True, exist_ok=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        if not PROTOCOL.exists():
            save(PROTOCOL, data)
    if json.loads(PROTOCOL.read_bytes()) != data:
        raise ValueError("Public component check changed")
    return digest(data)


def open_photo(item):
    if pope.sha(item[1]) != item[2]:
        raise ValueError("Photo changed")
    with Image.open(item[1]) as im:
        return im.convert("RGB")


def inspect(engine, item):
    img = open_photo(item)
    s = code.unrank(item[-1])
    result = relation_verify.inspect(engine, img, s)
    checks = result["checks"]
    whole = None
    if item[0] == "pope":
        whole = int(engine.score_presence_vlm(img, s.claims[0].cls) > 0)
    return dict(status=[c["status"] for c in checks], boxes=[c.get("box") for c in checks],
                relation=result["relation"], objects=bool(result["objects"]),
                consistent=bool(result["consistent"]), whole=whole)


def rank_crops(model, group, records):
    points, crops = [], []
    result = {}
    for key, item in group:
        image = open_photo(item)
        s = code.unrank(item[-1])
        result[key] = [None]*len(s.claims)
        for j, (obj, box) in enumerate(zip(s.claims, records[key]["boxes"], strict=True)):
            if box is not None:
                crops.append(object_rank.crop(image, box))
                points.append((key, j, obj.cls))
    for (key, j, cls), scores in zip(points, model.score(crops), strict=True):
        result[key][j] = object_rank.position(scores, cls)
    return result


def checked(dest, tag, group):
    data = json.loads(dest.read_bytes())
    if data["stamp"] != tag or set(data["records"]) != {k for k, _ in group}:
        raise ValueError("Provenance mismatch")
    return data["records"]


def loop(bank, tag, phase):
    start = time.monotonic()
    if phase == "boxes":
        model = verifier.GroundedClaimEngine(
            *(os.environ[x] for x in ("GDINO", "CLIP", "BLIP", "PILOTBIND_SSCD")), device="cuda")
    elif phase == "ranks":
        model = object_rank.ObjectRank(device="cuda")
    else:
        raise ValueError("Unknown stage")
    for j in range(0, len(bank), N):
        group = bank[j:j+N]
        dest = CACHE/f"{phase}-{j:04}.json"
        if not dest.exists():
            if phase == "boxes":
                rows = {k:inspect(model, r) for k, r in group}
            else:
                batch = checked(CACHE/f"boxes-{j:04}.json", tag, group)
                rows = rank_crops(model, group, batch)
            save(dest, dict(stamp=tag, records=rows))
        checked(dest, tag, group)
        if j % 256 == 0 or j+N >= len(bank):
            print(phase, j+len(group), len(bank), round(time.monotonic()-start, 1), flush=True)


def export(bank, labels, tag):
    records = {}
    for j in range(0, len(bank), N):
        group = bank[j:j+N]
        pred, ranks = (checked(CACHE/f"{p}-{j:04}.json", tag, group) for p in ("boxes", "ranks"))
        for k, item in group:
            obs = pred[k]
            if obs["objects"] != all(x == "CONFIRMED" for x in obs["status"]):
                raise ValueError("Bad object check")
            if obs["consistent"] != (obs["objects"] and obs["relation"] in ("NA", "CONFIRMED")):
                raise ValueError("Bad relation")
            if len(obs["status"]) != len(ranks[k]) or len(ranks[k]) != len(code.unrank(item[3]).claims):
                raise ValueError("Wrong number of objects")
            status = (obs["status"] + [""])[:2]
            rank = (ranks[k] + [None])[:2]
            records[k] = [item[2], *status, *rank, obs["relation"], obs["whole"]]
    with (OUT/"observations.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLS)
        for split, idx, k, label in labels:
            image, *checks = records[k]
            writer.writerow([split, idx, image, label, *checks])
    print("exported", len(labels), pope.sha(OUT/"observations.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if os.environ.get("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Use the remote research host")
    bank, labels = dataset()
    tag = seal(bank, labels, args.seal)
    print("protocol", tag, len(bank), flush=True)
    if args.seal:
        return
    if not args.export:
        del labels
        import torch
        if (not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
                or torch.cuda.device_count() != 1 or os.environ.get("CARD") != "7"):
            raise RuntimeError("Use authorized device 7 by UUID")
        for phase in ("boxes", "ranks"):
            loop(bank, tag, phase)
            gc.collect()
            torch.cuda.empty_cache()
        bank, labels = dataset()
        if tag != seal(bank, labels, False):
            raise ValueError("Protocol changed")
    export(bank, labels, tag)


if __name__ == "__main__":
    main()
