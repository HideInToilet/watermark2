"""Cached retrospective ablation on both carriers. No image generation or fitting."""
from pathlib import Path
import sys
import numpy as np
import run
from freeze import F,HERE,D,check,load,digest,pin

REF = dict(appd="c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39",
           dct="5b7b8ed898a541badfd3ed35d685b8f1efdf538e50fc41c608a480491600e711")


def main():
    sys.path.insert(0,str(F))
    import audit_veto as a
    import carrier_only as t
    import evaluate as e
    pin(F/"carrier_only.py","42ccee4f879848ea8ae170f216fc3160c3a95dd9ce6e2a35a717bd2c8c911bcf")
    rule = load(HERE/"plan.json",run.PLAN)["rule"]["readouts"]["two_state"]
    cal = load(D/"frozen/cal64_frozen_thresholds.json",run.CAL)["operating_points"]["plain_ddim50"]
    ledger = e.original()
    out = {}
    for label,arm,loader in (("appd",e.APPD,a.spatial),("dct",t.p.ARM,e.load)):
        data,hashes = loader(False)
        archive = load(F/(label+"_veto.json"),REF[label])
        check(archive["files"]==hashes,"Feature drift")
        th = cal[arm]["matched92"]["threshold"]
        table = {}
        for c in t.p.CONDITIONS:
            rows = [r for b in range(8) for r in data["D",b,c]]
            rec = [ledger[c,arm,"matched92",b,i] for b in range(8) for i in range(16)]
            sem = np.array([r["eligible"] and r["semantic"]>=th for r in rows])
            pc = np.array([r["pc_flag"] for r in rec])
            geo = t.score(rows,"two_state",np.array(rule["coefficients"]))>=rule["source_min"]
            prev = np.array([r["pre_pc_accept"] for r in rec])
            baseline = np.array([r["post_pc_accept"] for r in rec])
            check(np.array_equal(baseline,prev & ~pc),"PC history mismatch")
            ref = archive["results"][c]
            check(t.s.pack(baseline)==ref["base"]["mask"] and
                  int(np.sum(sem!=prev))==ref["pre_disagreements"],"Replay drift")
            masks = dict(original=baseline,replay=sem & ~pc,semantic=sem,both=sem & geo & ~pc,
                         no_pc=sem & geo,recovered=sem & geo & pc)
            table[c] = {k:dict(n=int(m.sum()),mask=t.s.pack(m)) for k,m in masks.items()}
        out[label] = dict(threshold=th,conditions=table)
    run.publish(HERE/"pc_ablation.json",dict(script=digest(Path(__file__)),plan=run.PLAN,
                cutoff=rule["source_min"],carriers=out))


if __name__=="__main__":
    main()
