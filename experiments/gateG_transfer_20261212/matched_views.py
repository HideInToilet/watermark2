"""Post hoc projection controls for the benign-only, key-excluded score."""
from pathlib import Path
import numpy as np

from freeze import HERE,F,digest,load,check,pin
import run
import benign_fit as b
import ranking
import heldout as h
import heldout_audit as ha

HELD = "b6d0466479786120a1f0c2ac438baa702aa886b171661c62a7c75dfd175b7e96"
REFERENCE = "dde629134262822e4a998f83dd29c67da734a86ff7cc9aa73d88ff5572dd98e6"
VIEWS = ("terminal_squared","both_raw","endpoint_path","difference","all_raw","numerator","two_state")


def features(profile,view):
    z = np.asarray(profile)
    check(z.shape==(7,22) and np.isfinite(z).all(),"Bad probe profile")
    a,c,beta = z[:,0],z[:,5],z[:,6]
    if view=="endpoint_path":
        return np.r_[c,beta]
    if view=="difference":
        return np.r_[c,a-beta]
    if view=="all_raw":
        return np.r_[a,beta,c]
    if view=="numerator":
        return np.r_[c,a-beta*c]
    return ranking.features(z,view)


def train(view):
    import probe as p
    check(view in VIEWS,"Unsupported view")
    files = load(F/"results.json",b.MANIFEST)
    def vectors(name,i,c):
        check(c in b.GENUINE,"Only benign inputs")
        f = f"{name}_{i}_{c}.json"
        part = load(F/files["probe_sha"][:16]/f,files["files"][f])
        check((part["cohort"],part["block"],part["condition"])==(name,i,c),"Source")
        if name=="C":
            check(part["key_sha"]==p.C_KEYS[i] and [x["pos"] for x in part["rows"]]==[0,1,2,3,10,11,12,13],
                  "Training membership")
        else:
            check(part["key_sha"] not in p.C_KEYS,"Calibration keys")
        return np.stack([features(x["profile"],view) for x in part["rows"] if x["eligible"]])
    bank = [np.vstack([vectors("C",i,c) for c in b.GENUINE]) for i in range(5)]
    cal = np.vstack([vectors("cal",0,c) for c in b.GENUINE])
    folds = {}
    for i in range(4):
        z = np.vstack([v for j,v in enumerate(bank) if j!=i])
        w = b.direction(z)
        folds[str(i)] = dict(w=w.tolist(),cut=float(np.min(cal@w)),n=len(z))
    return folds


def evaluate(view,folds,rows):
    by_condition = {k:[] for k in h.CONDITIONS}
    for r in rows:
        if r["row"]["base"]:
            m = r["identity"]
            f = folds[str(m["block"])]
            feat = features(r["row"]["profile"],view)
            check(len(feat)==(21 if view=="all_raw" else 14) and np.isfinite(feat).all(),"Bad view")
            margin = float(feat@f["w"]-f["cut"])
            by_condition[m["condition"]].append(dict(uid=m["source"],margin=margin))
    def scores(c):
        return [x["margin"] for x in by_condition[c]]
    true = [s for k in h.GENUINE for s in scores(k)]
    fake = scores("s150")
    check(true and fake,"Empty scores")
    return dict(margins=by_condition,accepted={k:sum(v>=0 for v in scores(k)) for k in h.CONDITIONS},
                min_true=min(true),max_fake=max(fake),at_no_loss=sum(v>=min(true) for v in fake))


def main():
    run.inspect()
    pin(HERE/"ranking.py","fc2879f26782e36585a7d98d3ce96eee4aa61131555e9d7c1a587697a869b739")
    pin(HERE/"benign_fit.py","62c1d31b6d0366b2c754820ea78e6c8c0943c779c21cd3fc903a1487999372d8")
    reference = load(HERE/"positive_holdout.json",REFERENCE)
    doc = load(HERE/"heldout.json",HELD)
    check(reference["heldout"]==HELD and doc["summary"]==ha.describe(doc["rows"],doc["folds"]),"Inputs")
    out = dict(script=digest(Path(__file__)),heldout=HELD,reference=REFERENCE,views={})
    for view in VIEWS:
        folds = train(view)
        for i,f in folds.items():
            ref = reference["folds"][i]["two_state"]
            check(f["n"]==ref["n"],"Unmatched fit size")
            if view=="two_state":
                check(np.allclose(f["w"],ref["w"],rtol=0,atol=1e-8) and abs(f["cut"]-ref["cut"])<1e-8,
                      "Two-state control changed")
        obs = evaluate(view,folds,doc["rows"])
        print(view,obs["accepted"],obs["min_true"],obs["max_fake"],obs["at_no_loss"])
        out["views"][view] = dict(folds=folds,**obs)
    run.publish(HERE/"controls"/out["script"][:16]/"matched_views.json",out)


if __name__=="__main__":
    main()
