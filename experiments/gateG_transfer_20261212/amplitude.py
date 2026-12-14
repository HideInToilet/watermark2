"""Fit a one-sided endpoint log-RMS residual using benign DCT profiles only."""
from pathlib import Path
import numpy as np
import benign_fit as b
from freeze import HERE,F,digest,check,pin,load
import matched_views as views
import run

MODES = {"endpoint":(),"last":(20,),"path":(16,17,18,19,20)}
ARMS = ("both_raw","numerator","two_state")


def split(profiles,mode):
    z = np.asarray(profiles,dtype=float)
    check(z.ndim==3 and z.shape[1:]==(7,22) and len(z)>0 and np.isfinite(z).all() and
          (z[:,:,16:22]>0).all(),"Invalid RMS")
    return z[:,:,MODES[mode]].reshape(len(z),-1),np.log(z[:,2:6,21]).mean(axis=1)


def fit(pos,cal):
    rules = {}
    for mode in MODES:
        x,y = split(pos,mode)
        mean,std = x.mean(0),x.std(0)
        check(np.all(std>1e-10),"Constant feature")
        a = (x-mean)/std
        w = np.linalg.solve(a.T@a + .1*len(a)*np.eye(a.shape[1]),a.T@(y-y.mean()))
        v,t = split(cal,mode)
        cut = float(np.min(t-y.mean()-((v-mean)/std)@w))
        rules[mode] = dict(mean=mean.tolist(),std=std.tolist(),w=w.tolist(),target=float(y.mean()),cut=cut)
    for mode in ARMS:
        w = b.direction(np.stack([views.features(r,mode) for r in pos]))
        rules[mode] = dict(w=w.tolist(),cut=float(min(views.features(r,mode)@w for r in cal)))
    return rules


def margins(profile,rules):
    if profile is None:
        return None
    out = {}
    for mode in MODES:
        f = rules[mode]
        x,y = split([profile],mode)
        score = y[0]-f["target"]-((x[0]-f["mean"])/f["std"])@f["w"]
        out[mode] = float(score-f["cut"])
    for mode in ARMS:
        f = rules[mode]
        out[mode] = float(views.features(profile,mode)@f["w"]-f["cut"])
    check(np.isfinite(list(out.values())).all(),"Nonfinite score")
    return out


def predictions(base,m):
    flags = {mode:bool(base and m is not None and m[mode]>=0) for mode in (*MODES,*ARMS)}
    flags["joint"] = flags["path"] and flags["two_state"]
    return dict(base=base,**flags)


def main():
    run.inspect()
    import probe as p
    pin(HERE/"matched_views.py","e7936ff9ab4f314c4b0ffabe15644bf809d53fa75f4d2420f414b4b980d2909a")
    pin(HERE/"benign_fit.py","62c1d31b6d0366b2c754820ea78e6c8c0943c779c21cd3fc903a1487999372d8")
    manifest = load(F/"results.json",b.MANIFEST)
    def bank(label,j):
        out = []
        for c in b.GENUINE:
            f = f"{label}_{j}_{c}.json"
            part = load(F/manifest["probe_sha"][:16]/f,manifest["files"][f])
            check((part["cohort"],part["block"],part["condition"])==(label,j,c),"Condition drift")
            if label=="C":
                check(part["key_sha"]==p.C_KEYS[j] and [r["pos"] for r in part["rows"]]==[0,1,2,3,10,11,12,13],
                      "Training identity")
            else:
                check(part["key_sha"] not in p.C_KEYS and len(part["rows"])==50,"Calibration drift")
            out.extend(r["profile"] for r in part["rows"] if r["eligible"])
        return np.stack(out)
    train = [bank("C",j) for j in range(5)]
    cal = bank("cal",0)
    prior = load(HERE/"positive_holdout.json",views.REFERENCE)
    full = load(HERE/"benign_fit.json","9cb5c9eab05d29e619312823e2775f40e2f7d1fdd5f6f5c32149cb366f545d99")["methods"]["positive"]
    folds = {}
    for i in ("all",0,1,2,3):
        use = [j for j in range(5) if j!=i]
        pos = np.vstack([train[j] for j in use])
        rules = fit(pos,cal)
        ref = prior["folds"][str(i)]["two_state"] if i!="all" else dict(w=full["weights"],cut=full["cutoffs"]["all_edits"])
        check(np.allclose(ref["w"],rules["two_state"]["w"],rtol=0,atol=1e-8) and
              abs(ref["cut"]-rules["two_state"]["cut"])<1e-8,"Frozen rule drift")
        folds[str(i)] = dict(keys=[p.C_KEYS[j] for j in use],n=len(pos),rules=rules)
    run.publish(HERE/"amplitude_fit.json",dict(script=digest(Path(__file__)),manifest=b.MANIFEST,
                n_cal=len(cal),folds=folds))
    print(len(cal),[(i,x["rules"]["path"]["cut"]) for i,x in folds.items()])


if __name__=="__main__":
    main()
