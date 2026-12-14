"""Small archive-only comparison of benign calibration and readout choices."""
import json
from pathlib import Path
import numpy as np
from freeze import F,HERE,check,digest,load
from audit import EDITS
import two_state as ts
import xl_paired as paired

MANIFEST = "3f9b9740eb3ce198da1cafd2486ed589fc37d7cfae64ed83b21761f8db509088"
SCREEN = "736f46c9f4a61f63f0aaea7288273bf4c645fc156b3f26160184aa5461ad2019"
GENUINE = ("clean", *EDITS)


def vec(r):
    if not r["eligible"]:
        return None
    a = np.asarray(r["profile"])
    check(a.shape==(7,22) and np.isfinite(a).all(),"Invalid profile")
    return np.r_[a[:,5],a[:,11]]


def source():
    archive = load(F/"results.json", MANIFEST)
    root = F/archive["probe_sha"][:16]
    def group(name,block,condition):
        file = f"{name}_{block}_{condition}.json"
        part = load(root/file,archive["files"][file])
        check((part["cohort"],part["block"],part["condition"])==(name,block,condition),"Provenance")
        return [vec(row) for row in part["rows"] if row["eligible"]]
    pos = [z for b in range(5) for c in GENUINE for z in group("C",b,c)]
    cal = {c:group("cal",0,c) for c in GENUINE}
    check(len(cal["clean"])==50,"Source calibration")
    return np.stack(pos),cal


def direction(pos):
    """Maximize mean alignment per unit regularized standard deviation."""
    cov = np.cov(pos.T)
    reg = cov + .1*np.diag(np.maximum(np.diag(cov),1e-12))
    w = np.linalg.solve(reg,pos.mean(0))
    return w/np.linalg.norm(w)


def rules(pos):
    pad = np.zeros(7)
    unit = np.r_[0.,np.full(5,.2),0.]
    return dict(frozen=ts.WEIGHTS,endpoint=np.r_[direction(pos[:,:7]),pad],
                residual=np.r_[pad,unit],equal=np.r_[unit,unit],positive=direction(pos))


def summarize(rows,cut):
    table = {}
    for r in rows:
        group = table.setdefault(r["group"],dict(n=0,base=0,keep=0))
        group["n"] += 1
        group["base"] += int(r["base"])
        group["keep"] += int(r["base"] and r["score"] is not None and r["score"]>=cut)
    return table


PAIRED = "cfc0959e5081d738fc5ca6f3e55858c53adfffaf0ab0813cf74fe8277c853ee7"


def observations():
    seen = load(HERE/"screen23.json",SCREEN)
    check(seen["plan"]==ts.PLAN,"Plan")
    for i,u in enumerate(seen["units"][:8]):
        check(i==u["index"],"Nonconsecutive screen")
        data = load(HERE/ts.PLAN[:16]/"confirm"/str(i)/"result.json",u["sha"])["rows"]
        for c in (*GENUINE,"s150","s151"):
            row = data[c]
            check(row["base"]==u["decisions"][c]["base"],"Baseline")
            yield i,c,"sd21_"+("edits" if c in EDITS else c),row["base"],vec(row)
    paired_rows = load(HERE/"xl_paired.json",PAIRED)["rows"]
    for r in load(HERE/"xl_transfer.json",paired.ARCHIVE)["rows"]:
        m = r["identity"]
        if m["arm"]!=paired.ARM:
            continue
        if m["condition"]==paired.COND:
            r = paired_rows[m["slot"]]
            check(m==r["identity"],"Paired identity")
        yield m["uid"],m["condition"],"xl_"+m["condition"],r["base"],np.asarray(r["profile"])


def main():
    import run
    pos,cal = source()
    observed = list(observations())
    doc = dict(code=digest(Path(__file__)),manifest=MANIFEST,screen=SCREEN,xl=paired.ARCHIVE,
               paired=PAIRED,n_pos=len(pos),n_cal={c:len(xs) for c,xs in cal.items()},methods={})
    for name,w in rules(pos).items():
        scores = {c:float(np.min(np.stack(xs)@w)) for c,xs in cal.items()}
        cuts = dict(clean=scores["clean"],all_edits=min(scores.values()))
        if name=="frozen":
            check(abs(cuts["clean"]-ts.CUTOFF)<1e-8,"Calibration mismatch")
            cuts["clean"] = ts.CUTOFF
        rows = [dict(uid=i,condition=c,group=g,base=b,score=None if z is None else float(z@w))
                for i,c,g,b,z in observed]
        doc["methods"][name] = dict(weights=w.tolist(),minima=scores,cutoffs=cuts,rows=rows,
                                    results={k:summarize(rows,t) for k,t in cuts.items()})
        for k,t in cuts.items():
            table = summarize(rows,t)
            print(name,k,round(t,4),{g:(d["base"],d["keep"]) for g,d in table.items()})
    run.publish(HERE/"benign_fit.json",doc)


if __name__=="__main__":
    main()
