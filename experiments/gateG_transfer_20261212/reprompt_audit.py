"""Audit the selected Full-SSCD challenge; selection is based on archived baseline successes."""
from pathlib import Path
import json
import math
import numpy as np

from freeze import HERE,check,pin,digest,load
import run
import amplitude as amp
import reprompt_probe as rp

CODE = "3cc060dc142645472907283673a47327f4e61e89be7d6d9f2f29b08568a7309f"
FIT = load(HERE/"amplitude_fit.json",rp.FIT)
TH = 0.08438182195952518


def summarize(rows,pc):
    keys = [(i,p,c) for i,positions in enumerate(rp.CASES) for p in positions for c in rp.CONDITIONS]
    real = [(x["identity"]["block"],x["identity"]["pos"],x["identity"]["condition"]) for x in rows]
    check(real==keys,"Challenge coverage")
    out = {}
    for row in rows:
        m = row["identity"]
        i,p,c = m["block"],m["pos"],m["condition"]
        fold = FIT["folds"][str(i)]
        check(m["key"] not in fold["keys"] and m["key"] in FIT["folds"]["all"]["keys"]
              and m["code"]==CODE and m["fit"]==rp.FIT,"Key or fit mismatch")
        check(m["uid"]==50+i*10+(100 if p>=10 else 0)+p%10 and
              m["pc_seed"]==1600000+1000*i+p*10+rp.CONDITIONS.index(c),"Input identity")
        check(row["eligible"]==(row["profile"] is not None)==(row["score"] is not None),"Eligibility")
        check(row["pre"]==(row["eligible"] and math.isfinite(row["score"]) and row["score"]>=TH),"Semantic")
        dr = row["drift"]
        check(all(math.isfinite(v) for v in dr.values()) and
              row["flag"]==(dr["cos_drift"]>pc["cos"] or dr["ham_bits"]>pc["ham"]),"PC")
        check(row["base"]==(row["pre"] and not row["flag"]),"Decision")
        margins = amp.margins(row["profile"],fold["rules"])
        check((margins is None and row["margins"] is None) or (margins is not None and
              all(abs(v-row["margins"][k])<1e-8 for k,v in margins.items())),"Score drift")
        for name,base in (("pre",row["pre"]),("post",row["base"])):
            flags = amp.predictions(base,margins)
            check(row[name+"_flags"]==flags,"Flag drift")
            entry = out.setdefault(name,{}).setdefault(c,dict(n=0,archived=0,replay_mismatch=0,
                                                           **dict.fromkeys(flags,0)))
            entry["n"] += 1
            entry["archived"] += int(m["archived"])
            entry["replay_mismatch"] += int(m["archived"]!=row["pre"])
            for k,v in flags.items():
                entry[k] += int(v)
    check(len(set(r["rgb"] for r in rows))==len(rows),"Duplicate observation")
    return out


def main():
    pin(HERE/"reprompt_probe.py",CODE)
    _,_,p = run.inspect()
    import stageC1_confirm100_runner as c1
    pc = dict(cos=p["sscd_cos_drift_q99"],ham=p["sscd_q128_ham_q99"])
    cal = load(rp.h.C/"cal50_frozen_thresholds.json",rp.h.CAL)
    check(cal["arms"][rp.ARM]["plain_ddim50"]["primary_94"]["threshold"]==TH,"Threshold")
    rows = []
    for i in range(4):
        for m,path,_,dest in rp.inventory(i):
            r = json.loads(dest.read_bytes())
            check(m==r["identity"] and rp.pixels(c1,path,m)[1]==r["rgb"],"RGB mismatch")
            scores = amp.margins(r["profile"],FIT["folds"][str(i)]["rules"])
            r.update(file=digest(dest),margins=scores,pre_flags=amp.predictions(r["pre"],scores),
                     post_flags=amp.predictions(r["base"],scores))
            rows.append(r)
    summary = summarize(rows,pc)
    for group,table in summary.items():
        for c,v in table.items():
            print(group,c,v)
    run.publish(HERE/"reprompt_challenge.json",dict(script=digest(Path(__file__)),pc=pc,threshold=TH,
                fit=rp.FIT,summary=summary,rows=rows))


if __name__=="__main__":
    main()
