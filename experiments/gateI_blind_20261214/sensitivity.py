"""Separate secondary analyses. Preserve original Gate I scores and outcomes."""
from pathlib import Path
import argparse
import json
import numpy as np
import analysis as a

HERE = Path(__file__).resolve().parent
RAW = "fea525d5ac88877720afe846259ae14d38e7018444049c3dde555b57706b272b"
WORKER = "8d79cd8254a184495a2554cb6278cb69ef7747b4f9e513b33540991227138ee1"


def batches(study, x, omit=None):
    for name, idx, metric in [("code_37_Q",[0,4],"Q"),("code_perpendicular",list(range(8)),"perpendicular")]:
        for k,s,cut in study.fitted(x[:,:,idx],omit):
            if k==metric:
                cal = study.fit & ~study.f
                if omit is not None:
                    cal &= study.block!=omit
                yield name,s,s[cal].min(axis=0),cut


def assess(study,x,omit=None):
    out = {}
    for k,s,low,high in batches(study,x,omit):
        metrics = study.evaluate(-s,-low)
        tests = study.n & (s[:,0]<low[0])
        out[k] = dict(low=low.item(), high=high.item(), target=s[study.t].item(),
                      other=s[~study.dev & study.f & ~study.t].item(),
                      normal_min=s[study.n].min().item(),
                      normal_losses=[(r["uid"],r["condition"]) for r,b in zip(study.rows,tests) if b],
                      repair=metrics["stack_repair"].item(),loss=metrics["stack_loss"].item(),
                      window_loss=metrics["window_loss"].item(),rank=metrics["rank"].item(),
                      dev_forged=[(r["uid"],v.item(),bool(v<low)) for i,(r,v) in enumerate(zip(study.rows,s))
                                  if study.f[i] and study.dev[i] and study.block[i]==omit])
    return out


def compare(study,x):
    results = {}
    masks = []
    for k,s,low,high in batches(study,x):
        for side,v,cut in [("low",-s,-low),("high",s,high)]:
            m = study.evaluate(v,cut)
            success = (m["stack_survive"]==0)&(m["stack_loss"]==0)
            window = (m["window_survive"]==0)&(m["window_loss"]==0)
            rank = m["rank"]==28
            masks.append((side,np.stack([rank,success,window])))
            results[k+"_"+side] = dict(extreme=int(rank.sum()),success=int(success.sum()),
                         window=int(window.sum()),repaired=int(m["stack_repair"].sum()))
    for label,sides in [("any_low",["low"]),("either_side",["low","high"])]:
        union = np.logical_or.reduce([values for side,values in masks if side in sides])
        results[label] = dict(zip(["extreme","success","window"],union.sum(axis=1).tolist()))
    return results


def geom_fit(study, omit=None):
    x = study.array("geometry")[:,0,[0,4]]
    keep = study.fit.copy()
    if omit is not None:
        keep &= study.block!=omit
    wn = a.weights(study.ids,keep & ~study.f)
    wf = a.weights(study.ids,keep & study.f)
    mu = wn @ x
    sd = np.maximum(np.sqrt(wn @ ((x-mu)**2)),1e-8)
    z = (x-mu)/sd
    direction = wf @ z
    direction /= np.linalg.norm(direction)
    score = z @ direction
    cut = score[keep & ~study.f].max()
    m = a.single(study.evaluate(score[:,None],np.array([cut])))
    m.update(mu=mu.tolist(),sd=sd.tolist(),direction=direction.tolist(),
             false_rejections=[(r["uid"],r["condition"]) for i,r in enumerate(study.rows)
                               if study.n[i] and score[i]>cut])
    return m,z


def geometry(study, rows):
    fit,z = geom_fit(study)
    rng = np.random.Generator(np.random.PCG64(202612142))
    directions = rng.standard_normal((512,2))
    directions /= np.linalg.norm(directions,axis=1)[:,None]
    scores = z @ directions.T
    cuts = scores[study.fit & ~study.f].max(axis=0)
    r = study.evaluate(scores,cuts)
    window = int(((r["window_loss"]==0)&(r["window_survive"]==0)).sum())
    strong = int(((r["stack_loss"]==0)&(r["stack_survive"]==0)).sum())
    ref = {t["png"] for t in study.rows if t["panel"]=="test"}
    all6 = {}
    for row in rows:
        if row["uid"] not in study.ids[~study.dev]:
            continue
        v = ((np.asarray(row["geometry"])-fit["mu"])/fit["sd"]) @ fit["direction"]
        all6.setdefault(str(row["uid"]),{})[row["condition"]] = dict(
            score=float(v),high=bool(v>fit["cut"]),base=row["png"] in ref)
    a.ensure(len(all6)==8 and all(len(e)==6 for e in all6.values()),"Six conditions")
    summary = {}
    for cond in ("clean","jpeg25","blur3","erasing25","reprompt_sd15","reprompt_sd21"):
        summary[cond] = dict(high=sum(g[cond]["high"] for g in all6.values()),
                above_clean=sum(g[cond]["score"]>g["clean"]["score"] for g in all6.values()),
                above_normals=sum(g[cond]["score"]>max(item["score"] for name,item in g.items()
                                  if not name.startswith("reprompt")) for g in all6.values()),
                median=float(np.median([g[cond]["score"] for g in all6.values()])))
    return dict(fit=fit,leave_key_out=[geom_fit(study,k)[0] for k in range(4)],
                random_window=window,random_stack=strong,random_ge_rank=int((r["rank"]>=fit["rank"]).sum()),
                paired=all6,summary=summary)


def compute(primary, extra):
    rows = a.validate(primary)
    study = a.Study(rows)
    a.ensure(extra["source"]==RAW and extra["worker"]==WORKER,"Worker")
    from hashlib import sha256
    for name,expected in (("supplement196.py",WORKER), ("supplement.md",extra["protocol"])):
        a.ensure(sha256((HERE/name).read_bytes()).hexdigest()==expected, name)
    controls = extra["rows"]
    a.ensure(len(controls)==74 and len({r["png"] for r in controls})==74, "Image coverage")
    for r,s in zip(rows,controls):
        a.ensure(all(r[k]==s[k] for k in ("uid","condition","png")),"Control identity")
    rd = np.asarray([r["random"] for r in controls[:56]])
    a.ensure(rd.shape==(56,512,8) and np.isfinite(rd).all(),"Random controls")
    x = study.array("code")
    return dict(worker=WORKER,source=RAW,code=assess(study,x),matched=compare(study,rd),
                leave_key_out=[assess(study,x,k) for k in range(4)],geometry=geometry(study,controls),
                diagnostics=dict(random_mean_square=float(np.mean(rd**2)),
                    max_code_delta=max(r["delta"] for r in controls[:56]),
                    max_geometry_delta=max(r["geo_delta"] for r in controls[:56])))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("control",type=Path)
    parser.add_argument("digest")
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    d = compute(a.verified(args.raw,RAW),a.verified(args.control,args.digest))
    d["controls_sha256"] = args.digest
    with args.out.open("x",encoding="utf8") as out:
        json.dump(d,out,indent=2,allow_nan=False)
    print(d["code"],d["matched"],d["geometry"]["summary"])
