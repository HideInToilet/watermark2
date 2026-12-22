"""Validate clean, benign, rewrite and null reads. Optional fixed rank check, no tuning."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter

from PIL import Image

from claimbind import object_rank
from experiments import relation_protocol as p
from experiments import run_relation_panel as run

TASKS = p.TASKS + ("WrongKey",)
ROOT = Path(os.environ["ROOT"])


def material(group, tag):
    src = run.record(group)
    data = json.loads(src.read_bytes())
    expected = {(i,t) for i in group for t in TASKS}
    rows = {(r["i"],r["task"]):r for r in data["records"]}
    if data["stamp"] != tag or set(rows) != expected or len(rows) != len(data["records"]):
        raise ValueError("Incomplete group")
    for task in p.TASKS:
        arrays = run.fetch(run.path(task,group), tag,group)
        for i,x,z in zip(group,arrays["rgb"],arrays["latent"],strict=True):
            image = Image.fromarray(x)
            for t in ([task,"WrongKey"] if task=="Clean" else [task]):
                r = rows[i,t]
                if (run.pixel(image) != r["rgb"] or
                        hashlib.sha256(z.tobytes()).hexdigest() != r["inversion"]):
                    raise ValueError("Misaligned input")
                yield r,image


def annotate(queries, model):
    entries = []
    boxes, targets = [], []
    for r, im in queries:
        i = r["i"]
        d = r["read"]
        if d["global_pass"] != bool(d["detected"] and d["rho"] is not None and d["rho"] >= p.RHO):
            raise ValueError("Global decision drift")
        issued = p.code.rank(p.intent(i))
        obs = None if d["payload"] is None else p.code.unrank(d["payload"])
        checks = d["checks"]
        if bool(obs) != bool(checks) or bool(obs) and not (d["detected"] and d["crc"]):
            raise ValueError("Untrusted payload")
        if d["objects"] != bool(checks and all(v["status"]=="CONFIRMED" for v in checks)):
            raise ValueError("Object drift")
        if (d["consistent"] != (d["objects"] and d["relation"] in ("NA", "CONFIRMED"))
                or d["full"] != (d["global_pass"] and d["consistent"])):
            raise ValueError("Verification drift")
        bins = []
        if model is not None and obs:
            for c,v in zip(obs.claims,checks,strict=True):
                item = dict(kind=c.kind,rank=None,exact_count=None)
                bins.append(item)
                if c.kind == "count":
                    item["exact_count"] = bool(c.value == v["det_count"] == v["vlm_count"])
                elif "box" in v:
                    boxes.append(object_rank.crop(im, v["box"]))
                    targets.append((c.cls,item))
        entries.append((dict(i=i,group=p.keygroup(i),tag=p.cases()[i]["tag"],task=r["task"],
                            image=r["rgb"],detected=int(d["detected"]),crc=int(d["crc"]),
                            readable=int(obs is not None),exact=int(d["payload"]==issued),
                            global_pass=int(d["global_pass"]),objects=int(d["objects"]),
                            relation=d["relation"],consistent=int(d["consistent"]),
                            full=int(d["full"]),full_exact=int(d["full"] and d["payload"]==issued)),bins))
    if model is not None:
        for j in range(0,len(boxes),16):
            scores = model.score(boxes[j:j+16])
            for (name,item),s in zip(targets[j:j+16],scores,strict=True):
                item["rank"] = object_rank.position(s,name)
    for row,bins in entries:
        if model is not None:
            row["ranks"] = json.dumps([r["rank"] for r in bins])
            row["ranked"] = int(row["full"] and object_rank.accepts(bins,exact=True))
            row["ranked_exact"] = row["ranked"]*row["exact"]
        yield row


def study(rows):
    table = {(r["i"],r["task"]):r for r in rows}
    assert len(table)==len(rows)==p.N*len(TASKS)
    by = {i:table[i,"Clean"]["tag"] for i in range(p.N)}
    metrics = [k for k in rows[0] if k not in ("i","group","tag","image","task","relation","ranks")]
    out = {}
    for tag in ["all",*sorted(set(by.values()))]:
        ids = [i for i in by if tag=="all" or by[i]==tag]
        q = dict(n=len(ids))
        for task in TASKS:
            subset = [table[i,task] for i in ids]
            q[task] = {k:sum(r[k] for r in subset) for k in metrics}
            q[task]["directions"] = dict(Counter(r["relation"] for r in subset))
        for k in ("global_pass","exact","full","full_exact","ranked","ranked_exact"):
            if k not in metrics:
                continue
            good = [i for i in ids if all(table[i,t][k] for t in p.ORDINARY)]
            q["retain_"+k] = len(good)
            if k != "exact":
                gate = k.replace("_exact","")
                q["joint_"+k] = sum(not table[i,"RepromptSD21"][gate] for i in good)
        out[tag] = q
    return out


def main(mode):
    tag = p.lock(run.__file__)
    if mode not in ("base","rank") or os.getenv("PILOTBIND_REMOTE")!="1":
        raise ValueError("Invalid postprocessing mode")
    if mode=="rank" and os.getenv("CARD")!="7":
        raise RuntimeError("Only card 7 is authorized for this check")
    model = object_rank.ObjectRank(device="cuda") if mode=="rank" else None
    result = []
    for group in p.groups():
        result.extend(annotate(material(group,tag),model))
        if group[0]%64==0:
            print(mode,len(result),flush=True)
    summary = study(result)
    dest=p.PUBLIC/(mode+".csv")
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    tmp.replace(dest)
    p.save(p.PUBLIC/(mode+".json"),dict(protocol=tag,program=p.sha(__file__),
           rank=p.sha(object_rank.__file__),data=p.sha(dest),results=summary))
    print(mode,len(result),summary["all"]["Clean"],flush=True)


if __name__=="__main__":
    main(sys.argv[1])
