"""Normal-only, moment-based likelihood diagnostic and fixed-dimensional controls."""
from pathlib import Path
import json
from hashlib import sha256
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
I = ROOT.parent/"gateI_blind_20261214"
J = ROOT.parent/"gateJ_transfer_20261214"
sys.path.insert(0,str(I))
import analysis as a
from analysis import ensure

PLAN = "8a9a0199854975c2a0966e44c1922f87a973eff35bc463faca8ff15b1326e0a3"


def moments(x,weights,q):
    """x has axes (observation, control, time). Axis 1 column 0 is the actual trajectory."""
    r = x.shape[-1]
    m = np.einsum("i,ijk->jk",weights,x)
    s = (np.einsum("i,ijk,ijl->jkl",weights,x-m,x-m,optimize=True)+np.eye(r))/2
    inv = np.linalg.inv(s)
    scalar = np.linalg.slogdet(s)[1]+np.einsum("ij,ijk,ik->i",m,inv,m)
    lin = -np.einsum("ijk,jkl,jl->ij",x,inv,m)
    quad = np.einsum("ijk,jkl,ijl->ij",x,inv-np.eye(r),x)/2
    diag = np.diagonal(s,axis1=1,axis2=2)
    logdiag = (np.log(diag)+(x-m)**2/diag-x*x).sum(axis=2)/2
    t = lin+quad+scalar/2
    q2 = ((x-m)**2).sum(axis=2)
    out = dict(T=t,linear=lin,quadratic=quad,diagonal=logdiag,Q=q2)
    if q is not None:
        radial = (x*x).sum(axis=2)
        ensure(np.all(radial<q),"Invalid norm")
        out["sphere"] = t+radial/2+((q-r-2)/2)*np.log1p(-radial/q)
    return out


def scores(x,w,dimensions):
    r = x.shape[2]
    ensure(r==len(dimensions)*4,"Group size")
    raw = [moments(x[:,:,j*4:(j+1)*4],w,q) for j,q in enumerate(dimensions)]
    total = {name:sum(d[name] for d in raw) for name in raw[0]}
    total["single37"] = sum(moments(x[:,:,j*4:j*4+1],w,q)["T"] for j,q in enumerate(dimensions))
    if r>4:
        total["joint"] = moments(x,w,None)["T"]
    return total


def compute(rows,x,dims,development,panels):
    ids = np.array([r["uid"] for r in rows])
    group = np.array([r["panel"] for r in rows])
    attack = np.array([r["condition"].startswith("reprompt") for r in rows])
    gate = np.array([r["H"] for r in rows],bool)
    ok = np.array(["unavailable" not in r for r in rows])
    train = (group==development) & ~attack & ok
    w = a.weights(ids,train)
    ensure(x.shape==(len(ids),513,len(dims)*4) and np.isfinite(x).all(),"Matched frames")
    stats = scores(x,w,dims)
    slim = [{k:v for k,v in r.items() if k not in ("random","x")} for r in rows]
    results = {}
    for method,v in stats.items():
        cut = v[train].max(axis=0)
        deny = (v>cut)&ok[:,None]
        for i,r in enumerate(slim):
            r[method] = float(v[i,0]) if ok[i] else None
        d = dict(cut=float(cut[0]))
        for panel in panels:
            use = group==panel
            normal,forged = use & ~attack,use & attack
            losses = (deny & (normal&gate)[:,None]).sum(axis=0)
            survive = ((~deny) & (forged&gate)[:,None]).sum(axis=0)
            passed_own = ((~deny)&forged[:,None]).sum(axis=0)
            control = (losses[1:]==0)&(survive[1:]==0)
            pairs = []
            for uid in np.unique(ids[forged]):
                one = (ids==uid) & ok
                if not np.any(normal & one) or not np.any(forged & one):
                    continue
                delta = v[forged&one].mean(axis=0)-v[normal&one].mean(axis=0)
                pairs.append((uid,delta))
            pair_info = {}
            if pairs:
                mean = np.mean([p[1] for p in pairs],axis=0)
                pair_info = dict(delta=float(mean[0]),by_source={str(i):float(y[0]) for i,y in pairs},
                        random_delta_ge=int(np.sum(mean[1:]>=mean[0])),
                        random_delta_quantiles=np.quantile(mean[1:],[.05,.5,.95]).tolist())
            d[panel] = dict(n_normal=int(normal.sum()),n_attack=int(forged.sum()),
                prior_normal=int((normal&gate).sum()),prior_survive=int((forged&gate).sum()),
                loss=int(losses[0]),survive=int(survive[0]),alone_survive=int(passed_own[0]),
                random_success=int(control.sum()),random_zero_loss=int((losses[1:]==0).sum()),
                random_survive=np.bincount(survive[1:]).tolist(),paired=pair_info)
        results[method]=d
    return dict(results=results,rows=slim,fallback=int((~ok).sum()),
                random_mean_square=float(np.mean(x[ok,1:]**2)))


def dct(dev,test):
    plan = a.verified(ROOT/"plan.json",PLAN)
    for k,pin in plan.items():
        ensure(sha256((ROOT/k).read_bytes()).hexdigest()==pin,"DCT plan")
    rows = []
    for label,doc,n in (("dev",dev,22),("test",test,29)):
        ensure(doc["plan"]==PLAN and doc["group"]==label and len(doc["rows"])==n,"Panel")
        rows.extend(doc["rows"])
    ensure(len({r["rgb"] for r in rows})==51 and len({r["uid"] for r in rows})==13,"Coverage")
    ensure(all(r["q"]==2041 for r in rows if "x" in r),"Subspace")
    data = np.asarray([[r["x"],*r["random"]] if "x" in r else np.zeros((513,4)) for r in rows])
    out = compute(rows,data,[2041],"dev",["test"])
    primary = out["results"]["T"]["test"]
    ensure([primary[k] for k in ("n_normal","n_attack","prior_normal","prior_survive")]==[21,8,21,1],"Archived gate")
    out["advance"] = primary["loss"]==primary["survive"]==out["fallback"]==0 and primary["random_success"]<.05*512
    return out


def full():
    plan = a.verified(J/"plan.json","3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe")
    initial = a.verified(I/"measurements.json",plan["training"]["measurements.json"])
    ctr = a.verified(I/"controls.json",plan["training"]["controls.json"])
    ext = a.verified(J/"blind_all.json","369bd0b3871a4f567e6e010a0b8a50761844f71426ef5b52b29a2c2afc34671a")
    rows,x = [],[]
    def add(r,g,random):
        ensure([t["q"]-1 for t in r["diagnostics"]]==[4885,4901],"Full ranks")
        rows.append(dict(uid=r["uid"],condition=r["condition"],panel=g,H=r["gate_h"]))
        x.append([r["features"]["code"],*random])
    for r,c in zip(initial["rows"],ctr["rows"][:56],strict=True):
        ensure(c["png"]==r["png"],"Control mismatch")
        add(r,r["panel"],c["random"])
    for r in ext["rows"]:
        if r["base"]:
            add(r,"transfer",r["random"])
    ensure(len(rows)==79,"Coverage")
    return compute(rows,np.array(x),[4885,4901],"dev",["test","transfer"])


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


if __name__=="__main__":
    results = dict(dct=dct(read("dev"),read("test")),full=full())
    with (ROOT/"results.json").open("x",encoding="utf8") as f:
        json.dump(results,f,allow_nan=False,indent=2)
    for key,v in results.items():
        print(key,v.get("advance"),v["fallback"],v["random_mean_square"])
        for method,table in v["results"].items():
            print(method,table["cut"],[(k,t["loss"],t["survive"],t["alone_survive"],t["random_success"],
                  t["paired"].get("delta")) for k,t in table.items() if k!="cut"])
