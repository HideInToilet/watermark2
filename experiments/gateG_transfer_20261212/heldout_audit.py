"""Paired checks on Gate C out-of-fit positions and leave-one-key-out refits."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from freeze import F, HERE, check, digest, pin, load
import audit
import benign_fit as b
import heldout as h
import ranking
import run
import two_state as ts

PROBE = "b4b078a54f18660666688686bc41e60a99cedb0362af2491e9be961d3be74976"
MID = load(HERE/"midpoint.json",h.MID)["cutoff"]
POS = load(HERE/"benign_fit.json",h.FIT)["methods"]["positive"]
RULE = load(HERE/"plan.json",ts.PLAN)["rule"]
TH = 25.30360835826584
PC = 9.120000000000061


def refit():
    import probe as p
    manifest = load(F/"results.json",b.MANIFEST)
    check(len(set(p.C_KEYS))==5,"Key duplication")
    def shard(cohort,block,c):
        file = f"{cohort}_{block}_{c}.json"
        part = load(F/manifest["probe_sha"][:16]/file,manifest["files"][file])
        check((part["cohort"],part["block"],part["condition"])==(cohort,block,c),"Source")
        if cohort=="C":
            check(part["key_sha"]==p.C_KEYS[block],"Key mismatch")
            check([r["pos"] for r in part["rows"]]==[0,1,2,3,10,11,12,13],"Fit positions")
        else:
            check(part["key_sha"] not in p.C_KEYS,"Calibration key")
        return part["rows"]
    data = {("C",block,c):shard("C",block,c) for block in range(5)
            for c in (*b.GENUINE,"sibling_imprint_s150")}
    cal = np.stack([b.vec(r) for r in shard("cal",0,"clean")])
    check(cal.shape==(50,14),"Calibration")
    output = {}
    for omit in (None,0,1,2,3):
        w = ranking.fit(data,"two_state",omit)
        pos,neg = ranking.training(data,"two_state",omit)
        bottom,top = float(min(cal@w)),float(max(neg@w))
        cut = (bottom+top)/2
        if omit is None:
            check(np.allclose(w,ts.WEIGHTS,rtol=0,atol=1e-8) and abs(cut-MID)<1e-7,"Fit changed")
        else:
            output[str(omit)] = dict(omitted_key=p.C_KEYS[omit],train_keys=[k for j,k in enumerate(p.C_KEYS)
                                      if j!=omit],n_pos=len(pos),n_neg=len(neg),weights=w.tolist(),
                                      clean_min=bottom,negative_max=top,cut=cut)
    return output


def decide(r,fold):
    base = r["base"]
    check(type(base) is bool and (not base or r["eligible"]),"Impossible decision")
    z = b.vec(r)
    f = r["scores"].get("two_state")
    if r["eligible"]:
        check(np.isfinite(z).all() and abs(f-float(z@ts.WEIGHTS))<1e-7,"Feature mismatch")
    pos = None if z is None else float(z@POS["weights"])
    held = None if z is None else float(z@fold["weights"])
    frozen = base and f>=ts.CUTOFF
    oneclass = base and pos>=POS["cutoffs"]["all_edits"]
    flags = dict(base=base,high=frozen,mid=base and f>=MID,positive=oneclass,
                 combined=frozen or oneclass,leave_key_out=base and held>=fold["cut"])
    for m in ("spectrum","trajectory_unkeyed","trajectory"):
        flags[m] = base and r["scores"][m]>=RULE["readouts"][m]["source_min"]
    return dict(positive=pos,held=held,accept=flags)


def describe(rows,folds):
    expected = [(i,p,c) for i in range(4) for p in h.POSITIONS for c in h.CONDITIONS]
    actual = [(r["identity"]["block"],r["identity"]["pos"],r["identity"]["condition"]) for r in rows]
    check(actual==expected,"Incomplete or reordered rows")
    seen = {}
    for rec in rows:
        ident,r = rec["identity"],rec["row"]
        i,p,c = ident["block"],ident["pos"],ident["condition"]
        fold = folds[str(i)]
        check(ident["script"]==PROBE and ident["fit"]==h.FIT and ident["mid"]==h.MID
              and ident["plan"]==ts.PLAN and ident["key_sha"]==fold["omitted_key"]
              and ident["key_sha"] not in fold["train_keys"],"Provenance")
        check(ident["source"]==50+10*i+(100 if p==14 else 0)+4
              and ident["dataset"]==("SDP" if p==14 else "COCO"),"Prompt mismatch")
        check(r["pc_seed"]==ident["pc_seed"]==1500000+i*1000+p*10+h.CONDITIONS.index(c),"PC seed")
        check(len(bytes.fromhex(rec["rgb"]))==32 and len(bytes.fromhex(rec["file"]))==32,"Digest")
        check(ident["clean_sha"]==seen.setdefault((i,p),ident["clean_sha"]),"Unpaired image")
        audit.replay(r,RULE,TH,PC)
        prediction = decide(r,fold)
        check(prediction["accept"]==rec["decision"]["accept"],"Decision drift")
        for k in ("positive","held"):
            val = rec["decision"][k]
            check((val is None and prediction[k] is None) or
                  (val is not None and prediction[k] is not None and abs(val-prediction[k])<1e-7),"Score drift")
    check(len(set(seen.values()))==8 and len({r["rgb"] for r in rows})==56,"Duplicate source")
    def summarize(group):
        names = group[0]["decision"]["accept"]
        totals = {k:sum(x["decision"]["accept"][k] for x in group) for k in names}
        scores = [r["row"]["scores"]["two_state"] for r in group if r["row"]["base"]]
        return dict(n=len(group),before_pc=sum(r["row"]["pre_base"] for r in group),
                    minimum=min(scores,default=None),maximum=max(scores,default=None),**totals)
    return {dataset:{c:summarize([r for r in rows if r["identity"]["condition"]==c and
                        (dataset=="all" or r["identity"]["dataset"]==dataset)]) for c in h.CONDITIONS}
            for dataset in ("all","COCO","SDP")}


def main():
    pin(HERE/"heldout.py",PROBE)
    pin(HERE/"audit.py","03f13e81275e8749d179fd0c242ea354c740877a96a275397ce2e95d80d29161")
    pin(HERE/"ranking.py","fc2879f26782e36585a7d98d3ce96eee4aa61131555e9d7c1a587697a869b739")
    pin(HERE/"benign_fit.py","62c1d31b6d0366b2c754820ea78e6c8c0943c779c21cd3fc903a1487999372d8")
    _,th,pc = run.inspect()
    check(th==TH and pc["dinov2_128_ham_q99"]==PC,"Baseline")
    import stageC1_confirm100_runner as c1
    folds = refit()
    rows = []
    for i in range(4):
        for meta,path,_,dest in h.inventory(i):
            with Image.open(path) as src:
                im = src.convert("RGB")
            if meta["edit_seed"] is not None:
                im = c1.apply_distortion(im,meta["condition"],seed=meta["edit_seed"])
            rec = json.loads(dest.read_bytes())
            check(rec["identity"]==meta and sha256(im.tobytes()).hexdigest()==rec["rgb"],"Input drift")
            rec.update(file=digest(dest),decision=decide(rec["row"],folds[str(i)]))
            rows.append(rec)
    summary = describe(rows,folds)
    doc = dict(script=digest(Path(__file__)),probe=PROBE,midpoint=MID,high=ts.CUTOFF,
               folds=folds,summary=summary,rows=rows)
    run.publish(HERE/"heldout.json",doc)
    for k,v in summary["all"].items():
        print(k,v)


if __name__=="__main__":
    main()
