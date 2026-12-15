"""Compare analytic second moments with fixed Gaussian frames and frozen decisions."""
from pathlib import Path
import sys,json
import numpy as np
from hashlib import sha256
ROOT = Path(__file__).resolve().parent
I = ROOT.parent/"gateI_blind_20261214"
L = ROOT.parent/"gateL_field_20261214"
sys.path.insert(0,str(I))
from analysis import ensure,weights,verified
PLAN = "c80bf17ac76d948db200008204ff56b51c716e69eb4a56aa9c08c6a6c593d5fd"
GROUPS = ("dev","test","transfer")


def metric(x,w,t,kind):
    m = np.einsum("i,ijk->jk",w,x)
    z = x-m
    if kind=="energy":
        return (z*z).sum(axis=2)
    axis = -m if kind=="clean" else np.einsum("i,ijk->jk",t,z)
    axis /= np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-12)
    return np.einsum("ijk,jk->ij",z,axis)


def evaluate(docs,ref):
    plan = verified(ROOT/"plan.json",PLAN)
    for k,h in plan.items():
        ensure(sha256((ROOT/k).read_bytes()).hexdigest()==h,"Plan")
    rows = []
    for group,d,n in zip(GROUPS,docs,(26,30,23),strict=True):
        ensure(d["plan"]==PLAN and d["group"]==group and len(d["rows"])==n,"Cohort")
        for t in d["rows"]:
            ensure(t["panel"]==group and t["plan"]==PLAN,"Group")
            rows.append(t)
    for r,old in zip(rows,ref,strict=True):
        ensure(all(r[k]==old[k] for k in ("png","uid","condition")) and r["H"]==old["gate_h"],"Identity")
    ensure(len({r["png"] for r in rows})==79,"Duplicate image")
    ok = np.array(["z" in r for r in rows])
    labels = np.array([r["panel"] for r in rows])
    ids = np.array([r["uid"] for r in rows])
    attack = np.array(["reprompt" in r["condition"] for r in rows])
    gate = np.array([r["H"] for r in rows])
    dev = labels=="dev"
    w = weights(ids,dev & ~attack & ok)
    t = weights(ids,dev & attack & ok)
    x = np.array([[r["z"],*r["random"]] if valid else np.zeros((513,30)) for valid,r in zip(ok,rows)])
    ep = np.array([r["endpoint"] if valid else np.zeros(20) for valid,r in zip(ok,rows)])[:,None]
    ensure(np.isfinite(x).all() and np.isfinite(ep).all() and x.shape==(79,513,30),"Bank")
    diag = [i for i in range(20) if i%10<4]
    cross = [i for i in range(20) if i%10>=4]
    ablations = dict(primary=x[:,:,:20],diagonal=x[:,:,diag],cross=x[:,:,cross],native=x[:,:,20:],endpoint=ep,
                     clean=x[:,:,:20],energy=x[:,:,:20])
    slim = [{k:v for k,v in r.items() if k not in ("plan","z","random","endpoint","diag")} for r in rows]
    table = {}
    for key,features in ablations.items():
        score = metric(features,w,t,key)
        cut = score[dev&ok&~attack].max(axis=0)
        denied = (score>cut)&ok[:,None]
        accepted = gate[:,None] & ~denied
        stats = dict(cut=float(cut[0]))
        for i,r in enumerate(slim):
            r[key] = float(score[i,0]) if ok[i] else None
        for label,sel in (("test",labels=="test"),("transfer",labels=="transfer"),("both",~dev)):
            normal = sel&~attack
            forged = sel&attack
            loss = (denied & (normal&gate)[:,None]).sum(axis=0)
            survive = accepted[forged].sum(axis=0)
            d = dict(normal=int(normal.sum()),loss=int(loss[0]),prior=int((forged&gate).sum()),
                     survive=int(survive[0]),alone_survive=int((~denied[forged,0]).sum()))
            if features.shape[1]>1:
                d.update(random_success=int(((loss[1:]==0)&(survive[1:]==0)).sum()),
                         random_survive=np.bincount(survive[1:]).tolist(),
                         random_no_loss=int((loss[1:]==0).sum()))
            stats[label]=d
        pairs = []
        for i in np.flatnonzero(attack&~dev&ok):
            norm = (ids==ids[i]) & ~attack & ok
            if not norm.any():
                continue
            diff = score[i]-score[norm].mean(axis=0)
            pairs.append(dict(uid=int(ids[i]),condition=rows[i]["condition"],num=int(norm.sum()),
                        higher=int((score[norm,0]<score[i,0]).sum()),increase=float(diff[0]),
                        random_ge=int((diff[1:]>=diff[0]).sum()) if len(diff)>1 else None))
        stats["paired"] = pairs
        table[key]=stats
    ctrl = x[ok,1:].reshape(-1,30)
    meta = [d for r in rows if "diag" in r for d in r["diag"]]
    ensure(len(meta)>0 and all([u["q"] for u in r["diag"]]==[4883,4899,16375]
                               for r in rows if "diag" in r),"Rank")
    main = table["primary"]["both"]
    return dict(usable=int(ok.sum()),max_error=max(r["error"] for r in meta),
          min_length=min(r["min_length"] for r in meta),random_ms=float(np.mean(ctrl**2)),
          max_abs_random_mean=float(np.max(np.abs(ctrl.mean(axis=0)))),
          max_cov_error=float(np.max(np.abs(np.cov(ctrl.T)-np.eye(30)))),
          advance=bool(ok.all() and main["loss"]==main["survive"]==0 and main["random_success"]<.05*512),
          stats=table,rows=slim)


def replay():
    old = verified(L/"results.json","42cb25ad8c91949dcc41645d14dedf9f294138edafedd28267e0c810d2af4b34")
    docs = [json.loads((ROOT/(g+".json")).read_bytes()) for g in GROUPS]
    return evaluate(docs,old["rows"])


if __name__=="__main__":
    out = replay()
    with (ROOT/"results.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
    print({k:v for k,v in out.items() if k not in ("stats","rows")})
    for k,v in out["stats"].items():
        print(k,v["cut"],v["both"])
    for t in out["rows"]:
        if t["panel"]!="dev" and t["H"] and "reprompt" in t["condition"]:
            print(t["uid"],t["condition"],t["primary"])
