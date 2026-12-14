"""Small, paired SD 2.1 archive check of the two-branch veto on AppD."""
from pathlib import Path
import sys
import numpy as np
import benign_fit as b
import xl_next as xl
from freeze import HERE, F, digest, load, check

D_LEDGER = "c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39"


def observations():
    sys.path.insert(0,str(F))
    import audit_veto
    archive = load(F/"appd_veto.json",D_LEDGER)
    data, files = audit_veto.spatial(False)
    check(files==archive["files"],"AppD provenance")
    for j in range(8):
        for c in (*b.GENUINE,"s150","cross"):
            label = {"s150":"sibling_imprint_s150","cross":"cross_imprint_s150"}.get(c,c)
            bits = int(archive["results"][label]["base"]["mask"],16)
            yield "D",j,c,bool((bits>>(127-16*j))&1),b.vec(data["D",j,label][0])
    seen = load(HERE/"screen23.json",b.SCREEN)
    for i in range(16):
        u = seen["units"][i]
        check(i==u["index"],"Gate G ordering")
        rows = load(HERE/b.ts.PLAN[:16]/"confirm"/str(i)/"result.json",u["sha"])["rows"]
        for c in (*b.GENUINE,"s150","s151"):
            check(rows[c]["base"]==u["decisions"][c]["base"],"Baseline")
            yield "G1" if i<8 else "G2",i,c,rows[c]["base"],b.vec(rows[c])


def summary(rows):
    table = {}
    for r in rows:
        group = "edits" if r["condition"] in b.EDITS else r["condition"]
        out = table.setdefault(r["set"],{}).setdefault(group,dict(n=0,base=0,keep=0,rescue=0,combined=0,missing=0))
        out["n"] += 1
        out["missing"] += int(r["base"] and r["profile"] is None)
        out["base"] += int(r["base"])
        for k in ("keep","rescue","combined"):
            out[k] += int(r["decision"][k])
    return table


def main():
    import run
    pos,cal = b.source()
    w = b.direction(pos)
    check(np.allclose(w,xl.RULE["weights"],rtol=0,atol=1e-9),"Weight drift")
    check(abs(min(float(z@w) for group in cal.values() for z in group)-xl.RULE["cutoffs"]["all_edits"])<1e-9,
          "Threshold drift")
    rows = [dict(set=name,index=i,condition=c,base=base,profile=None if v is None else v.tolist(),
                 decision=xl.decide(base,v)) for name,i,c,base,v in observations()]
    result = summary(rows)
    run.publish(HERE/"rescue.json",dict(code=digest(Path(__file__)),fit=xl.FIT,ledger=D_LEDGER,
                screen=b.SCREEN,rule_code=digest(HERE/"xl_next.py"),summary=result,rows=rows))
    for cohort,entries in result.items():
        print(cohort,entries)


if __name__=="__main__":
    main()
