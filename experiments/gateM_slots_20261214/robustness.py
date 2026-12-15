"""Historical secondary readout, source deletions and normal-only external utility."""
from pathlib import Path
import json
import numpy as np
from hashlib import sha256
import moments as m

G_HASH = "c38b5263e4aa71ba227ae6a6a6f18a8e7fa73425197182f3868e0ba8b5369364"
D_HASH = "3755222be7d48d73c23cc7fad81be95f8ed0fd2ddb82e9238e05f1ab1f4d6d2a"
T_HASH = "2f4300c971b15b5b64bc781a4d8e7560fa1c0de9ed3d6ba3457bcc1026febafe"


def evaluate():
    guard = m.a.verified(m.ROOT/"guard.json",G_HASH)
    m.ensure(sha256((m.ROOT/"guard196.py").read_bytes()).hexdigest()==guard["worker"],"Utility worker")
    training = m.a.verified(m.ROOT/"dev.json",D_HASH)["rows"]
    archive = m.a.verified(m.ROOT/"test.json",T_HASH)["rows"]
    extra = guard["rows"]
    panel = m.a.verified(m.J/"panel.json",guard["panel"])
    actual = [(u["id"]["uid"],c,i["row"]["rgb"]) for b in panel["batches"] for u in b["units"]
              for c,i in u["arms"]["dct"].items() if i["row"]["raw"]["accept"]]
    m.ensure(actual==[(r["uid"],r["condition"],r["rgb"]) for r in extra],"Identity")
    d = training+archive+extra
    m.ensure(len({t["rgb"] for t in d})==75 and not any("reprompt" in t["condition"] for t in extra),"Utility coverage")
    x = np.array([[t["x"],*t["random"]] for t in d])
    ids = np.array([v["uid"] for v in d])
    dev = np.array([r["panel"]=="dev" for r in d])
    test = np.array([r["panel"]=="test" for r in d])
    attack = np.array(["reprompt" in t["condition"] for t in d])
    normal = test & ~attack
    target = (ids==296649)&attack
    m.ensure(target.sum()==1,"Target")
    guard_scores = m.compute(d,x,[2041],"dev",["guard"])
    ref = m.read("results")["dct"]["results"]
    for k,t in guard_scores["results"].items():
        m.ensure(abs(t["cut"]-ref[k]["cut"])<1e-10,"Frozen limits")
    keepers = []
    loo = []
    oof = []
    for uid in [None,*np.unique(ids[dev])]:
        fit = dev & (ids!=uid)
        w = m.a.weights(ids,fit)
        vals = m.moments(x,w,2041)["quadratic"]
        t = vals[target][0]
        head = vals[normal].max(axis=0)
        cut = vals[fit].max(axis=0)
        keepers.append(t>head)
        if uid is None:
            main = vals
        else:
            oof.append(vals[dev & ~fit])
        loo.append(dict(omit=int(uid) if uid is not None else None,target=float(t[0]),
            calibration_cut=float(cut[0]),archive_normal_max=float(head[0]),
            higher_normal=int((vals[normal,0]>=t[0]).sum()),
            calibration_loss_on_archive=int((vals[normal,0]>cut[0]).sum()),
            random_ahead=int((t[1:]>head[1:]).sum())))
    external = np.array([t["panel"]=="guard" for t in d])
    cut = np.vstack(oof).max(axis=0)
    t = main[target][0]
    head = main[normal|external].max(axis=0)
    return dict(source_deletion=loo,strict_all_real=bool(np.all(np.asarray(keepers)[:,0])),
           strict_all_random=int(np.logical_and.reduce(keepers)[1:].sum()),
           held_out_max=float(cut[0]),held_out_blocks_target=bool(t[0]>cut[0]),
           joint_zero_cost_order_random=int((t[1:]>head[1:]).sum()),joint_zero_cost_order_real=bool(t[0]>head[0]),
           gate_normal=int(sum(t["H"] for t in extra)),
           methods={k:dict(cut=guard_scores["results"][k]["cut"],
                  loss=guard_scores["results"][k]["guard"]["loss"],
                  random_zero_loss=guard_scores["results"][k]["guard"]["random_zero_loss"])
                  for k in ("T","quadratic")},
           normal_rows=guard_scores["rows"][-len(extra):])


if __name__=="__main__":
    doc = evaluate()
    with (m.ROOT/"robustness.json").open("x",encoding="utf8") as f:
        json.dump(doc,f,indent=2,allow_nan=False)
    print({k:v for k,v in doc.items() if k not in ("normal_rows","source_deletion")})
