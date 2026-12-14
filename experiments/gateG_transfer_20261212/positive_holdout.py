"""Cross-fit the benign-only direction and its endpoint-only control by key."""
import json
from pathlib import Path
import numpy as np

import benign_fit as b
import heldout as h
import heldout_audit as ha
from freeze import F,HERE,check,digest,load,pin
import run

MODES = {"endpoint":7,"two_state":14}


def fit(bank,cal):
    """Only eligible benign DCT vectors can enter this estimator."""
    check(set(bank)==set(range(5)) and set(cal)==set(b.GENUINE),"Missing source group")
    check(all(set(block)==set(b.GENUINE) for block in bank.values()),"Unexpected training condition")
    folds = {}
    for omit in (None,0,1,2,3):
        a = np.vstack([bank[j][c] for j in range(5) if j!=omit for c in b.GENUINE])
        check(a.shape[1]==14 and np.isfinite(a).all(),"Invalid fit input")
        part = {}
        for name,d in MODES.items():
            w = b.direction(a[:,:d])
            floor = {c:float(np.min(cal[c][:,:d]@w)) for c in b.GENUINE}
            part[name] = dict(n=len(a),w=w.tolist(),floors=floor,cut=min(floor.values()))
        if omit is None:
            ref = part["two_state"]
            check(np.allclose(ref["w"],ha.POS["weights"],atol=1e-8,rtol=0)
                  and abs(ref["cut"]-ha.POS["cutoffs"]["all_edits"])<1e-7,"Fit mismatch")
        else:
            folds[str(omit)] = part
    return folds


def profiles():
    import probe as p
    manifest = load(F/"results.json",b.MANIFEST)
    def fetch(kind,i,c):
        check(c in b.GENUINE,"Unsupported calibration data")
        filename = f"{kind}_{i}_{c}.json"
        part = load(F/manifest["probe_sha"][:16]/filename,manifest["files"][filename])
        check((part["cohort"],part["block"],part["condition"])==(kind,i,c),"Source mismatch")
        if kind=="C":
            check(part["key_sha"]==p.C_KEYS[i] and
                  [r["pos"] for r in part["rows"]]==[0,1,2,3,10,11,12,13],"Source identity")
        else:
            check(part["key_sha"] not in p.C_KEYS,"Calibration overlap")
        return np.stack([b.vec(r) for r in part["rows"] if r["eligible"]])
    return fit({i:{c:fetch("C",i,c) for c in b.GENUINE} for i in range(5)},
               {c:fetch("cal",0,c) for c in b.GENUINE})


def evaluate(rows,folds):
    result = {}
    for x in rows:
        m = x["identity"]
        params = folds[str(m["block"])]
        a = b.vec(x["row"])
        r = result.setdefault(m["condition"],dict(n=0,base=0,endpoint=0,two_state=0))
        r["n"] += 1
        if not x["row"]["base"]:
            continue
        check(a is not None,"Missing features")
        r["base"] += 1
        for name,d in MODES.items():
            theta = params[name]
            r[name] += int(a[:d]@theta["w"]>=theta["cut"])
    return result


def ranking(rows):
    """Retrospective ranking at zero additional genuine losses."""
    clean = [x for x in rows if x["identity"]["condition"] in h.GENUINE and x["row"]["base"]]
    fake = [x for x in rows if x["identity"]["condition"]=="s150" and x["row"]["base"]]
    def test(f):
        a = [f(x["row"]) for x in clean]
        z = [f(x["row"]) for x in fake]
        return dict(min_true=min(a,default=None),max_fake=max(z,default=None),
                    survive=sum(t>=min(a) for t in z) if a else None)
    metrics = {name:test(lambda r:r["scores"][name]) for name in ha.RULE["readouts"]}
    metrics["semantic"] = test(lambda r:r["semantic"])
    return dict(n_true=len(clean),n_fake=len(fake),scores=metrics)


def main():
    pin(HERE/"heldout_audit.py","f1d83b0f9162868585abc9be2f47356b3adf2a5712994c33e2b3296ae69e4e27")
    run.inspect()
    folds = profiles()
    path = HERE/"heldout.json"
    held = json.loads(path.read_bytes())
    check(held["script"]==digest(HERE/"heldout_audit.py") and
          ha.describe(held["rows"],held["folds"])==held["summary"],"Evaluation mismatch")
    summary = evaluate(held["rows"],folds)
    ranks = ranking(held["rows"])
    run.publish(HERE/"positive_holdout.json",dict(script=digest(Path(__file__)),heldout=digest(path),
                folds=folds,summary=summary,ranking=ranks))
    print(summary,ranks)


if __name__=="__main__":
    main()
