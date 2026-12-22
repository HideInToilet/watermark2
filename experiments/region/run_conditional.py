"""Run an issuer-only receiver on the fixed signed, control and rewrite inversions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time

from claimbind import conditional as receiver
from experiments import relation_protocol as p
from experiments import run_relation_panel as run

import run_region_panel as region

STUDIES = ("original", "region")
PUBLIC = region.ROOT / "outputs/conditional22/public"
PRIVATE = region.ROOT / "outputs/conditional22/private"
METHODS = ("original", "conditional", "pooled")
FIELDS = (
    "i",
    "group",
    "tag",
    "task",
    "image",
    "detected",
    "global_pass",
    *[f"{m}_{k}" for m in METHODS for k in ("crc", "readable", "exact")],
)


def plan(create=False):
    if os.getenv("PILOTBIND_REMOTE") != "1" or os.getenv("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use remote CPU")
    meta = dict(
        intent=p.lock(run.__file__),
        region=region.lock(),
        scripts={
            q: p.sha(f)
            for q, f in (("run_conditional.py", __file__), ("conditional.py", receiver.__file__))
        },
        studies=list(STUDIES),
        methods=list(METHODS),
        background="Original 553-task transport counts known. Region study uses the same authorized issuers and prompts on 200 new emissions.",
        primary="Correct payload on all 553 JPEG25 queries. Paired gains and losses for conditional minus original, resample 28 issuer groups.",
        secondary="Clean, all five correct, invalid or valid but wrong reads, exact plus global plus visual on the original study, controls, unchanged per-tag reporting in region.",
        ablation="Pooled combines the four latent channels within a radial band. Conditional uses band by channel. Both hold out all repetitions of the scored bit.",
        invariants="Fixed pilot and header decision, frozen global gate, same list and checksum. No query label, task, prompt or image supplied to transport.",
        visual="For exact positive endpoints, join the frozen inspector for matching pixels and decoded declarations. Unresolved reads cannot be counted as rejected.",
    )
    path = PUBLIC / "protocol.json"
    if create:
        PRIVATE.mkdir(exist_ok=True, parents=True)
        PUBLIC.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            p.save(path, meta)
    if json.loads(path.read_bytes()) != meta:
        raise ValueError("Changed study design")
    return meta, p.fingerprint(meta)


def payload(decision):
    if decision["detected"] and decision["crc_ok"]:
        try:
            return p.code.rank(p.code.unpack(decision["l32_bits"]))
        except ValueError:
            return None
    return None


def decode(carrier, latent):
    prior = carrier.decode_and_score_blind(latent)
    out = dict(original=prior)
    for name in METHODS[1:]:
        decoder = receiver.ConditionalReader(carrier, pooled=name == "pooled")
        q = decoder.decode_and_score_blind(latent)
        if any(q.get(k) != prior.get(k) for k in ("nonce_hat", "z_det", "detected")):
            raise ValueError("Different header or pilot")
        out[name] = q
    return dict(
        detected=bool(prior["detected"]),
        z=float(prior["z_det"]),
        variants={k: dict(crc=bool(v["crc_ok"]), payload=payload(v)) for k, v in out.items()},
    )


def material(stage, group, stamp):
    old = stage == "original"
    path = run.record(group) if old else region.observations(group)
    data = json.loads(path.read_bytes())
    tasks = p.TASKS if old else region.TASKS
    selected = {(i, t) for i in group for t in (*tasks, "WrongKey")}
    index = {(r["i"], r["task"]): r for r in data["records"]}
    if set(index) != selected or len(index) != len(data["records"]) or data["stamp"] != stamp:
        raise ValueError("Wrong read manifest")
    for t in tasks:
        file = run.path(t, group) if old else region.cache("query-" + t, group)
        arrays = run.fetch(file, stamp, group)
        for i, rgb, z in zip(group, arrays["rgb"], arrays["latent"], strict=True):
            if z.shape != (4, 64, 64) or rgb.shape != (512, 512, 3):
                raise ValueError("Wrong stored payload dimensions")
            for k in [t, "WrongKey"] if t == "Clean" else [t]:
                r = index[i, k]
                if (
                    r["inversion"] != hashlib.sha256(z.tobytes()).hexdigest()
                    or r["rgb"] != hashlib.sha256(rgb.tobytes()).hexdigest()
                ):
                    raise ValueError("Pixel or latent drift")
                number = p.keygroup(i)
                if k == "WrongKey":
                    number = (number + 1) % (1 + p.keygroup(p.N - 1))
                yield r, p.issuer(number), z


def check(r, new):
    ref = r["read"]
    old = new["variants"]["original"]
    if (
        any(old[k] != ref[k] for k in ("payload", "crc"))
        or new["detected"] != ref["detected"]
        or abs(ref["z"] - new["z"]) > 1e-9
    ):
        raise ValueError("The original reader did not reproduce the archived decision")
    if ref["global_pass"] != bool(ref["detected"] and ref["rho"] is not None and ref["rho"] >= p.RHO):
        raise ValueError("Different global threshold")
    i = r["i"]
    row = dict(
        i=i,
        group=p.keygroup(i),
        tag=p.cases()[i]["tag"],
        task=r["task"],
        image=r["rgb"],
        detected=int(ref["detected"]),
        global_pass=int(ref["global_pass"]),
    )
    truth = p.code.rank(p.intent(i))
    for m, q in new["variants"].items():
        row[f"{m}_crc"] = int(q["crc"])
        row[f"{m}_readable"] = int(q["payload"] is not None)
        row[f"{m}_exact"] = int(q["payload"] == truth)
    return row


def evaluate(stage):
    meta, tag = plan()
    start = time.monotonic()
    original = stage == "original"
    batches = p.groups() if original else [g for a in region.ARMS for g in region.groups(a)]
    study = meta["intent" if original else "region"]
    rows = []
    for j, g in enumerate(batches):
        path = PRIVATE / f"{stage}-{g[0]:03d}.json"
        outputs = []
        existing = None if not path.exists() else json.loads(path.read_bytes())
        if existing and existing["stamp"] != tag:
            raise ValueError("Changed reader")
        for r, carrier, z in material(stage, g, study):
            q = decode(carrier, z) if existing is None else existing["records"][len(outputs)]["read"]
            outputs.append(
                dict(i=r["i"], task=r["task"], image=r["rgb"], inversion=r["inversion"], read=q)
            )
            rows.append(check(r, q))
        record = dict(stamp=tag, records=outputs)
        if existing is None:
            p.save(path, record)
        elif record != existing:
            raise ValueError("Changed queries")
        if j == 0 or (j + 1) % 16 == 0 or j + 1 == len(batches):
            print(stage, j + 1, len(batches), round(time.monotonic() - start, 2), flush=True)
    required = 4977 if original else 1600
    if len(rows) != required or len({(r["i"], r["task"]) for r in rows}) != required:
        raise ValueError("Incomplete rows")
    out = PUBLIC / f"{stage}.csv"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)
    print("validated", stage, len(rows), p.sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", *STUDIES))
    choice = parser.parse_args().stage
    if choice == "seal":
        print("locked", plan(True)[1])
    else:
        evaluate(choice)
