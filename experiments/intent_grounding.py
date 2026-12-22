"""Separate visual support from transport using the public GenEval intentions."""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

from PIL import Image

from experiments import relation_protocol as p
from experiments import run_relation_panel as run
from claimbind.relation_verify import inspect

SUPPORT = ("draft", *p.ORDINARY, "Unsigned", "RepromptSD21", "new_target")
D = p.CACHE/"known_claims"


def image_checks(engine, i, task, img, original):
    index = p.target(i) if task == "new_target" else i
    statement = p.intent(index)
    pixel = run.pixel(img)
    if original is not None:
        if original["rgb"] != pixel:
            raise ValueError("Changed input pixels")
        if original["read"]["payload"] == p.code.rank(statement):
            read = original["read"]
            return {"image":pixel, "reuse":1, **{k:read[k] for k in ("objects","relation","consistent","checks")}}
    return dict(image=pixel, reuse=0, **inspect(engine, img, statement))


def main():
    if os.getenv("PILOTBIND_REMOTE") != "1" or os.getenv("CARD") != "7":
        raise RuntimeError("Use the assigned remote GPU")
    import torch
    if torch.cuda.device_count()!=1 or not os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"):
        raise ValueError("Expected one visible GPU")
    base = p.lock(run.__file__)
    study = dict(base=base, code=p.sha(__file__), tasks=list(SUPPORT),
                 objective="Visual support under known declarations. Labels used only for diagnostics.",
                 new_target="Check public Reprompt target separately from original declaration.",
                 controls="Draft shares pilot and nonce with release. Unsigned uses an independent latent.")
    stamp = p.fingerprint(study)
    D.mkdir(exist_ok=True)
    path = p.PUBLIC/"grounding_protocol.json"
    if not path.exists():
        p.save(path,study)
    if json.loads(path.read_bytes())!=study:
        raise ValueError("Protocol changed")
    model = run.network()
    out = []
    start = time.monotonic()
    for group in p.groups():
        file = D/f"{group[0]:03d}.json"
        original = json.loads(run.record(group).read_bytes())
        if original["stamp"] != base:
            raise ValueError("Source read has a different protocol")
        lookup = {(r["i"],r["task"]):r for r in original["records"]}
        if not file.exists():
            records = []
            for t in SUPPORT:
                key = t if t!="new_target" else "RepromptSD21"
                images = run.fetch(run.path(key, group), base, group)["rgb"]
                for j,x in zip(group,images,strict=True):
                    prior = None if key == "draft" else lookup[j,key]
                    result = image_checks(model, j,t, Image.fromarray(x),prior)
                    records.append(dict(i=j,task=t,**result))
            p.save(file,dict(stamp=stamp,read=p.sha(run.record(group)),records=records))
        batch = json.loads(file.read_bytes())
        if batch["stamp"]!=stamp or batch["read"]!=p.sha(run.record(group)):
            raise ValueError("Changed diagnostic")
        if [(r["i"],r["task"]) for r in batch["records"]] != [(i,t) for t in SUPPORT for i in group]:
            raise ValueError("Incomplete group")
        for r in batch["records"]:
            i,t = r["i"],r["task"]
            design = p.target(i) if t=="new_target" else i
            checks = r["checks"]
            if len(checks) != len(p.intent(design).claims):
                raise ValueError("Unexpected number of verifications")
            out.append(dict(i=i,group=p.keygroup(i),tag=p.cases()[design]["tag"],task=t,image=r["image"],
                            reuse=r["reuse"],objects=int(r["objects"]),consistent=int(r["consistent"]),
                            relation=r["relation"],status1=checks[0]["status"],
                            status2=checks[1]["status"] if len(checks)==2 else "",
                            boxes=sum("box" in x for x in checks)))
        if group[0]%32==0:
            print(group[0],len(out),round(time.monotonic()-start,2),flush=True)
    dest=p.PUBLIC/"grounding.csv"
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    tmp.replace(dest)
    print("finished",len(out),p.sha(dest),flush=True)


if __name__ == "__main__":
    main()
