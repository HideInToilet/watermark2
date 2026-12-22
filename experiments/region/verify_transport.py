"""Verify declarations that lack a matched image and statement in published readouts."""

import argparse
import hashlib
import json
import os
import time

from experiments import relation_protocol as p
from experiments import run_relation_panel as run
from PIL import Image

import run_conditional as cond


def build(device):

    if os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Remote experiment host required")
    if device != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU mode requires hidden devices")
    return p.verifier.GroundedClaimEngine(
        *(os.environ[k] for k in ("GDINO", "CLIP", "BLIP", "PILOTBIND_SSCD")), device=device
    )


def effort(stage, device):
    started = time.monotonic()
    meta, tag = cond.plan()
    old = stage == "original"
    batches = p.groups() if old else [g for a in cond.region.ARMS for g in cond.region.groups(a)]
    stamp = meta["intent" if old else "region"]
    decisions = []
    engine = None
    for group in batches:
        chosen = group[0]
        full = json.loads((cond.PRIVATE / f"{stage}-{chosen:03d}.json").read_bytes())
        log = run.record(group) if old else cond.region.observations(group)
        archived = json.loads(log.read_bytes())
        if full["stamp"] != tag or archived["stamp"] != stamp:
            raise ValueError("Changed study")
        prior = {(r["i"], r["task"]): r for r in archived["records"]}
        for record in full["records"]:
            i, t = record["i"], record["task"]
            variants = record["read"]["variants"]
            orig = prior[i, t]
            if (
                record["image"] != orig["rgb"]
                or record["inversion"] != orig["inversion"]
                or orig["read"]["payload"] != variants["original"]["payload"]
            ):
                raise ValueError("Mismatched evidence")
            need = {}
            for m, res in variants.items():
                value = res["payload"]
                if value is None:
                    continue
                if old:
                    # Exact reads on original positives are fully covered by the frozen known-claim table.
                    if value == p.code.rank(p.intent(i)) and t in (
                        *p.ORDINARY,
                        "RepromptSD21",
                        "Unsigned",
                    ):
                        continue
                elif value == orig["read"]["payload"] and value == p.code.rank(p.intent(i)):
                    continue
                need.setdefault(value, []).append(m)
            if not need:
                continue
            task = "Clean" if t == "WrongKey" else t
            path = run.path(task, group) if old else cond.region.cache("query-" + task, group)
            batch = run.fetch(path, stamp, group)
            im = Image.fromarray(batch["rgb"][group.index(i)])
            z = batch["latent"][group.index(i)]
            if (
                run.pixel(im) != record["image"]
                or hashlib.sha256(z.tobytes()).hexdigest() != record["inversion"]
            ):
                raise ValueError("Mismatched image or latent")
            k = p.keygroup(i)
            if t == "WrongKey":
                k = (k + 1) % (p.keygroup(p.N - 1) + 1)
            if cond.decode(p.issuer(k), z) != record["read"]:
                raise ValueError("Different decision")
            if engine is None:
                engine = build(device)
                print("engine", device, round(time.monotonic() - started, 1), flush=True)
            for value, methods in need.items():
                result = p.verify.inspect(engine, im, p.code.unrank(value))
                if "original" in methods and result["consistent"] != orig["read"]["consistent"]:
                    raise ValueError("Stored inspector disagreement")
                for m in methods:
                    decisions.append(
                        dict(
                            i=i,
                            task=t,
                            method=m,
                            image=run.pixel(im),
                            relation=result["relation"],
                            statuses=[v["status"] for v in result["checks"]],
                            consistent=result["consistent"],
                            full=bool(orig["read"]["global_pass"] and result["consistent"]),
                        )
                    )
                print(
                    "verified",
                    i,
                    t,
                    methods,
                    result["consistent"],
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
    out = cond.PUBLIC / f"verified_{stage}.json"
    p.save(
        out,
        dict(
            stamp=tag,
            source=p.sha(__file__),
            study=stage,
            device=device,
            transport=p.sha(cond.PUBLIC / f"{stage}.csv"),
            decisions=decisions,
        ),
    )
    print("checked", stage, len(decisions), p.sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=cond.STUDIES)
    args = parser.parse_args()
    effort(args.study, "cpu")
