"""Compare fixed field derivatives and fixed Gaussian controls across the same cohorts."""
from pathlib import Path
import json
import numpy as np
import field as f
from field import a, ROOT, ensure

GROUPS = ("dev","test","transfer")


def evaluate(docs):
    rows,groups = [],[]
    for group,n,d in zip(GROUPS,[26,30,23],docs,strict=True):
        ensure(d["group"]==group and len(d["rows"])==n,"Coverage")
        ensure(d["worker"]==f.c.digest(ROOT/"field.py") and d["protocol"]==f.c.digest(ROOT/"protocol.md"),"Worker")
        ensure(d["grid"]==docs[0]["grid"] and d["prediction"]==docs[0]["prediction"],"Field")
        groups.extend([group]*n)
        rows.extend(d["rows"])
    ensure(len({r["png"] for r in rows})==79,"Repeated image")
    ok = np.array(["unavailable" not in r for r in rows])
    groups = np.array(groups)
    ids = np.array([t["uid"] for t in rows])
    dev = groups=="dev"
    forgery = np.array([t["condition"].startswith("reprompt") for t in rows])
    gate = np.array([t["gate_h"] for t in rows])
    fit = ok & dev
    normal = fit & ~forgery
    random = np.asarray([r["random"] if usable else np.zeros((512,6)) for usable,r in zip(ok,rows)])
    ensure(random.shape==(79,512,6) and np.isfinite(random).all(),"Random")
    slim = [{k:v for k,v in r.items() if k not in ("random","diag")} for r in rows]
    result = {}
    for feature in ("z","work","size"):
        x = np.asarray([r[feature] if usable else np.zeros(6) for usable,r in zip(ok,rows)])[:,None,:]
        if feature=="z":
            x = np.concatenate([x,random],axis=1)
        scores = a.score(x,ids,normal,fit & forgery)
        for metric in ("L","Q","perpendicular"):
            low = metric=="perpendicular"
            v = scores[metric]
            cut = v[normal].min(axis=0) if low else v[normal].max(axis=0)
            hit = (v<cut if low else v>cut) & ok[:,None]
            accepted = gate[:,None] & ~hit
            key = feature+"_"+metric
            d = dict(cut=float(cut[0]),low=low)
            for mask,label in [(groups=="test","test"),(groups=="transfer","transfer"),(~dev,"both")]:
                loss = (~accepted[mask & ~forgery]).sum(axis=0)
                survivors = accepted[mask & forgery].sum(axis=0)
                d[label] = dict(loss=int(loss[0]),survive=int(survivors[0]))
                if feature=="z":
                    d[label].update(random_success=int(((loss[1:]==0)&(survivors[1:]==0)).sum()),
                        random_no_loss=int((loss[1:]==0).sum()),
                        random_survivors=np.bincount(survivors[1:]).tolist())
            result[key] = d
            for i,row in enumerate(slim):
                row[key] = float(v[i,0]) if ok[i] else None
    primary = result["z_L"]["both"]
    return dict(advance=bool(primary["loss"]==primary["survive"]==0 and primary["random_success"]<.05*512),
                grid=docs[0]["grid"],mode=docs[0]["prediction"],n=int(ok.sum()),
                max_error=max(v["error"] for r in rows if "diag" in r for v in r["diag"]),
                random_mean_square=float(np.mean(random[ok]**2)),results=result,rows=slim)


if __name__=="__main__":
    path = ROOT/f.c.digest(ROOT/"field.py")[:16]
    files = [path/g/"field.json" for g in GROUPS]
    out = evaluate([json.loads(t.read_bytes()) for t in files])
    out["sha256"] = {g:f.c.digest(t) for g,t in zip(GROUPS,files)}
    with (ROOT/"results.json").open("x") as h:
        json.dump(out,h,allow_nan=False,indent=2)
    print(f.c.digest(ROOT/"results.json"),out["n"],out["mode"],out["grid"])
    for k,v in out["results"].items():
        print(k,v["cut"],v["both"])
    for r in out["rows"]:
        if r["condition"].startswith("reprompt") and r["gate_h"]:
            print(r["uid"],r["condition"],r["z_L"],r["z_Q"],r["z_perpendicular"])
