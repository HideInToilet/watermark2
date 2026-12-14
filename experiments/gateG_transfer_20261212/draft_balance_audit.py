"""Audit the read-only sign experiment and transfer of the existing DCT threshold."""
from pathlib import Path
import json
import math
import draft_balance as b
import draft_four_audit as a
from draft_balance import f,d,p,run,check,load,HERE,digest


def summarize(prior,units):
    check(a.summarize(prior["units"])==prior["summary"],"Parent records")
    check(len(units)==4,"Incomplete")
    packed = []
    for unit,source in zip(units,prior["units"],strict=True):
        check(unit["id"]==source["id"] and unit["code"]==b.CODE and unit["prior"]==b.PRIOR,"Identity")
        check(tuple(unit["rows"])==p.CONDS,"Condition coverage")
        for c,row in unit["rows"].items():
            src = source["arms"]["projected"][c]
            v = src["row"]
            check(row["parent"]==src["sha"] and len(row["rms"])==7 and
                  all(math.isfinite(r) and r>0 for r in row["rms"]),"Observation")
            x = row["original"]
            check((x["sign"],x["score"],x["gain"])==(v["sign"],v["band"]["score"],v["gain"]),"Replay")
            for method in ("original","balanced"):
                x = row[method]
                check(0<=x["raw"]<=8192 and x["sign"]==(x["gain"] is not None) and
                      (not x["sign"] or .3<=x["gain"]<=3.),"Sign evidence")
                score = x["score"]
                check(score is None or (x["sign"] and abs(score)<=1.00001),"Payload")
                packed.append((method,c,dict(sign=int(x["sign"]),decoded=int(score is not None),
                       low=int(f.passes(score,d.ra.TH,v["pc"])),high=int(f.passes(score,d.STRONG,v["pc"])))))
    out = {}
    for method in ("original","balanced"):
        table = out[method] = {}
        for label,cs in [*((c,(c,)) for c in p.CONDS),("edits",p.CONDS[1:4]),("reprompt",p.CONDS[4:])]:
            rows = [r for m,c,r in packed if m==method and c in cs]
            table[label] = dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in rows[0]})
    return out


if __name__=="__main__":
    prior = load(HERE/"draft_four.json",b.PRIOR)
    units = [json.loads((b.ROOT/f"{i}.json").read_bytes()) for i in range(4)]
    summary = summarize(prior,units)
    run.publish(HERE/"draft_balance.json",dict(script=digest(Path(__file__)),prior=b.PRIOR,
                units=units,summary=summary))
    for name,t in summary.items():
        print(name,t)
