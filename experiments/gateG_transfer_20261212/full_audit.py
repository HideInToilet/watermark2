"""Reconstruct fixed-position Full-SSCD outcomes before and after PC from frozen profiles."""
import json
from pathlib import Path
from math import isfinite
import amplitude as amp
from freeze import HERE,check,digest,load,pin
import full_panel as panel
import reprompt_audit as ra
import run

PROBE = "93fb2e23ff10e0bc1ce2c30d0db6bc116a7555f073dde8989cf65f4ec32de516"
CHALLENGE = "6f23c6a7561332d4d3e58a09653f105cbe16d908db416a668a84d21fa1251348"


def describe(rows,pc):
    order = [(i,p,c) for i in range(4) for p in panel.POSITIONS for c in panel.CONDITIONS]
    check([(r["identity"]["block"],r["identity"]["pos"],r["identity"]["condition"]) for r in rows]==order,
          "Fixed panel coverage")
    check(len({r["rgb"] for r in rows})==len(order),"RGB duplication")
    summary = {}
    for r in rows:
        m = r["identity"]
        i,p,c = m["block"],m["pos"],m["condition"]
        fold = ra.FIT["folds"][str(i)]
        check(m["code"]==PROBE and m["fit"]==ra.rp.FIT and m["key"] not in fold["keys"]
              and m["key"] in ra.FIT["folds"]["all"]["keys"],"Provenance")
        check(m["uid"]==50+10*i+(100 if p else 0) and
              m["pc_seed"]==1600000+1000*i+10*p+panel.CONDITIONS.index(c),"Identity")
        check(r["eligible"]==(r["profile"] is not None)==(r["score"] is not None),"Eligibility")
        check(r["pre"]==(r["eligible"] and isfinite(r["score"]) and r["score"]>=ra.TH),"Semantic decision")
        dr = r["drift"]
        check(all(isfinite(v) for v in dr.values()) and r["flag"]==
              (dr["cos_drift"]>pc["cos"] or dr["ham_bits"]>pc["ham"]),"Drift")
        check(r["base"]==(r["pre"] and not r["flag"]),"PC decision")
        values = amp.margins(r["profile"],fold["rules"])
        for name,accept in (("pre",r["pre"]),("post",r["base"])):
            flags = amp.predictions(accept,values)
            check(flags==r[name+"_flags"],"Decision drift")
            group = summary.setdefault(name,{}).setdefault(c,dict(n=0,archived=0,replay_mismatch=0,
                                                             **dict.fromkeys(flags,0)))
            group["n"] += 1
            group["archived"] += int(m["archived"])
            group["replay_mismatch"] += int(r["pre"]!=m["archived"])
            for k,v in flags.items():
                group[k] += int(v)
    return summary


def main():
    pin(HERE/"full_panel.py",PROBE)
    _,_,params = run.inspect()
    import stageC1_confirm100_runner as c1
    pc = dict(cos=params["sscd_cos_drift_q99"],ham=params["sscd_q128_ham_q99"])
    prior = load(HERE/"reprompt_challenge.json",CHALLENGE)
    check(pc==prior["pc"],"PC changed")
    used = {r["identity"]["uid"] for r in prior["rows"]}
    rows = []
    for i in range(4):
        fold = ra.FIT["folds"][str(i)]
        for m,path,_,dest in panel.inventory(i):
            r = json.loads(dest.read_bytes())
            check(r["identity"]==m and m["uid"] not in used and
                  r["rgb"]==panel.rp.pixels(c1,path,m)[1],"Source drift")
            v = amp.margins(r["profile"],fold["rules"])
            r.update(file=digest(dest),pre_flags=amp.predictions(r["pre"],v),post_flags=amp.predictions(r["base"],v))
            rows.append(r)
    summary = describe(rows,pc)
    run.publish(HERE/"full_panel.json",dict(script=digest(Path(__file__)),summary=summary,rows=rows,
                challenge=CHALLENGE,fit=panel.rp.FIT,threshold=ra.TH,pc=pc))
    for group,table in summary.items():
        for k,v in table.items():
            print(group,k,v)


if __name__=="__main__":
    main()
