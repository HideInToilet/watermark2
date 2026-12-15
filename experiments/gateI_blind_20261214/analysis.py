"""Replay a locked archive. Only development rows affect the scores and cuts."""
from pathlib import Path
from hashlib import sha256
import json
import argparse
import numpy as np

HERE = Path(__file__).resolve().parent
PLAN = "56327459ec6824f9b17cd392b56f308d9a631f268d17f94e757b95488b222909"
TARGET = 237511


def ensure(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified(path, digest):
    data = path.read_bytes()
    ensure(sha256(data).hexdigest()==digest, path.name)
    return json.loads(data)


def validate(doc):
    plan = verified(HERE/"plan.json", PLAN)
    for f, h in plan["files"].items():
        ensure(sha256((HERE/f).read_bytes()).hexdigest()==h, f)
    ensure(doc["plan"]==PLAN and doc["gpu"] in range(4), "Unknown experiment")
    rows = doc["rows"]
    ensure(len(rows)==56 and len({r["png"] for r in rows})==56, "Missing or duplicated images")
    ensure(len({(r["uid"],r["condition"]) for r in rows})==56, "Duplicate unit")
    for phase, n, f in [("dev",26,3),("test",30,2)]:
        sub = [r for r in rows if r["panel"]==phase]
        ensure(len(sub)==n and len({r["uid"] for r in sub})==8, "Panel")
        ensure(sum(r["condition"]=="reprompt_sd15" for r in sub)==f, "SD1.5")
    ensure(len({r["uid"] for r in rows})==16, "Source overlap")
    for r in rows:
        ensure(r["condition"] in ("reprompt_sd15","clean","jpeg25","blur3","erasing25"), "Condition")
        ensure(0<=r["score_delta"]<1e-6 and type(r["gate_h"]) is bool, "Invalid baseline")
        ensure(np.isfinite([r[k] for k in ("early","amplitude","late","semantic","snr")]).all(), "Nonfinite")
        ensure(r["gate_h"]==(r["early"]>=0 and r["amplitude"]>=0 and
               (r["amplitude"]>.003 or r["late"]<=.06)), "Gate H")
        if "unavailable" in r:
            ensure("features" not in r, "Ambiguous fallback")
            continue
        x = np.asarray(r["random"])
        ensure(x.shape==(512,8) and np.isfinite(x).all(), "Random bank")
        for name in ("full","mid","code","geometry","endpoint"):
            v = np.asarray(r["features"][name])
            ensure(v.shape==(8,) and np.isfinite(v).all(), "Features")
    return rows


def weights(ids, select):
    keys, count = np.unique(ids[select],return_counts=True)
    ensure(len(keys)>0, "Empty calibration")
    return select * sum((ids==i)/n for i,n in zip(keys,count))/len(keys)


def score(x, ids, normal, forged):
    """Shape = images x independently fitted frames x coordinates."""
    wn, wf = weights(ids,normal), weights(ids,forged)
    mu = np.einsum("i,ijk->jk", wn, x)
    sd = np.maximum(np.sqrt(np.einsum("i,ijk->jk", wn,(x-mu)**2)), 1e-8)
    z = (x-mu)/sd
    u = np.einsum("i,ijk->jk", wf,z)
    u /= np.maximum(np.linalg.norm(u,axis=-1,keepdims=True), 1e-14)
    linear = np.einsum("ijk,jk->ij",z,u)
    q = np.sum(z*z, axis=-1)
    return dict(Q=q, L=linear, L2=linear**2, perpendicular=np.maximum(0.,q-linear**2),
                raw=(x*x).sum(axis=-1))


class Study:
    def __init__(self, rows):
        self.rows = rows
        self.ids = np.array([r["uid"] for r in rows])
        self.block = np.array([r["block"] for r in rows])
        self.dev = np.array([r["panel"]=="dev" for r in rows])
        self.ok = np.array(["features" in r for r in rows])
        self.f = np.array([r["condition"].startswith("reprompt") for r in rows])
        self.n = ~self.f & ~self.dev
        self.t = self.f & ~self.dev & (self.ids==TARGET)
        ensure(self.t.sum()==1, "Target")
        self.original = np.array([r["gate_h"] for r in rows])
        self.window = np.array([0 <= r["amplitude"] <= .003 for r in rows])
        self.fit = self.dev & self.ok

    def array(self,name):
        if name=="random":
            return np.array([r["random"] if ok else np.zeros((512,8))
                             for r,ok in zip(self.rows,self.ok)])
        return np.array([r["features"][name] if ok else np.zeros(8)
                         for r,ok in zip(self.rows,self.ok)])[:,None,:]

    def fitted(self,x,omit=None):
        keep = self.fit.copy()
        if omit is not None:
            keep &= self.block!=omit
        for name, s in score(x,self.ids,keep & ~self.f, keep & self.f).items():
            yield name,s,s[keep & ~self.f].max(axis=0)

    def evaluate(self, s, cut):
        exceed = (s>cut) & self.ok[:,None]
        outcomes = {"alone":exceed,"stack":exceed | ~self.original[:,None],
                    "window":(exceed & self.window[:,None]) | ~self.original[:,None]}
        result = {}
        for key, denied in outcomes.items():
            result[key+"_loss"] = denied[self.n].sum(axis=0)
            result[key+"_survive"] = (~denied[self.f & ~self.dev]).sum(axis=0)
            result[key+"_repair"] = denied[self.t][0]
        t = s[self.t][0]
        normal = self.n & self.ok
        g = np.stack([s[normal & (self.ids==i)].max(axis=0) for i in np.unique(self.ids[normal])])
        def rank(a):
            return (t>a).sum(axis=0)+.5*(t==a).sum(axis=0)
        result.update(cut=cut,target=t,rank=rank(s[normal]),source_rank=rank(g),
                      paired=rank(s[normal & (self.ids==TARGET)]),gap=t-g.max(axis=0),
                      normal_max=g.max(axis=0),first=s[self.f & ~self.dev & ~self.t][0])
        return result


def single(metrics):
    return {k:v.item() for k,v in metrics.items()}


def analyze(doc):
    rows = validate(doc)
    a = Study(rows)
    ensure(a.ok[a.t].all(), "Target has no stable measurement, retain Gate H")
    outcomes, random_stats, loo = {}, {}, {}
    scores = [{k:r[k] for k in ("panel","uid","condition","gate_h","amplitude","late","same_blind_tuple")}
              for r in rows]
    for name in ("full","mid","code","endpoint","geometry","random"):
        x = a.array(name)
        for idx, tag in [(list(range(8)),name), ([0,4],name+"_37")]:
            for metric,s,cut in a.fitted(x[:,:,idx]):
                label = tag+"_"+metric
                m = a.evaluate(s, cut)
                if name=="random":
                    ref = outcomes[label.replace("random","full")]
                    random_stats[label] = dict(
                        repaired=int(m["window_repair"].sum()),
                        success=int(((m["window_loss"]==0)&(m["window_survive"]==0)).sum()),
                        full_success=int(((m["stack_loss"]==0)&(m["stack_survive"]==0)).sum()),
                        ge_rank=int((m["rank"]>=ref["rank"]).sum()),
                        ge_source_rank=int((m["source_rank"]>=ref["source_rank"]).sum()),
                        ge_gap=int((m["gap"]>=ref["gap"]).sum()),
                        quantiles={k:np.quantile(m[k],[.05,.5,.95]).tolist() for k in
                                   ("rank","source_rank","gap","target","cut","stack_loss")},
                        histogram=np.bincount(m["source_rank"].astype(int),minlength=9).tolist())
                    continue
                outcomes[label] = single(m)
                for r,v,ok in zip(scores,s[:,0],a.ok):
                    r[label] = float(v) if ok else None
        if name=="full":
            for b in range(4):
                _,s,cut = next(a.fitted(x,omit=b))
                loo[str(b)] = single(a.evaluate(s,cut))
    primary = outcomes["full_Q"]
    valid = [r for r in rows if "features" in r]
    diags = [d for r in valid for d in r["diagnostics"]]
    audit = dict(usable=len(valid), max_score_delta=max(r["score_delta"] for r in rows),
                 different_tuples=[[r["uid"],r["condition"]] for r in rows if not r["same_blind_tuple"]],
                 min_norm=min(d["smallest"] for d in diags),
                 max_split_error=max(d["split_error"] for d in diags),
                 max_orthogonality_error=max(d["frame_error"] for d in diags),
                 random_mean_square=float(np.mean(a.array("random")[a.ok]**2)),
                 test_source_counts={str(i):int(np.sum((a.ids==i)&a.n)) for i in np.unique(a.ids[a.n])})
    return dict(plan=PLAN,primary_pass=bool(primary["window_loss"]==primary["window_survive"]==0),
                audit=audit, methods=outcomes, random=random_stats, leave_key_out=loo, scores=scores)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("digest")
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    doc = analyze(verified(args.source,args.digest))
    doc["measurements_sha256"] = args.digest
    with args.out.open("x",encoding="utf8") as out:
        json.dump(doc,out,indent=2,allow_nan=False)
    print(doc["audit"],doc["methods"]["full_Q"],doc["random"]["random_Q"])
