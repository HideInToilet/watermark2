"""Audit two blind readout changes on the same 48 archived projected images."""
from pathlib import Path
from hashlib import sha256
import json
import math
import numpy as np
import draft_read as rd
from draft_read import d,p,a,run,check,digest,pin,load,HERE

READ = "b2252d072c28ed551a00c91ec7b9178a5a121f84f643d5c74f74ddb3d395c6d1"
BAND = "56d839b7c20daf9ce81dac9f8f56005dbdf9ed2dbd7756e4a9a61195c2d32d6c"


def fingerprint(obj):
    return sha256(json.dumps(obj,allow_nan=False,indent=2).encode()).hexdigest()


def validate(unit,c,entry):
    m = unit["id"]
    v = unit["variants"]["projected"]
    r = v["rows"][c]
    y,z = entry["template"],entry["band"]
    img = v["png"] if c=="clean" else v["evidence"][c]["png"]
    check(y["identity"]==dict(code=READ,slot=m["slot"],uid=m["uid"],condition=c,image=img,
          prior=rd.PRIOR) and z["identity"]==dict(code=BAND,parent=fingerprint(y)),"Evidence")
    check(y["score"]==r["score"] and y["ecc"]==r["eligible"] and
          y["standard"]==(r["margins"] or {}).get("two_state"),"Standard replay")
    if y["ecc"]:
        profile = np.asarray(y["profile"])
        check(y["sign"] and profile.shape==(7,22) and np.isfinite(profile).all() and
              y["profile"][4:]==r["profile"][4:],"High bands")
        rules = d.ra.FIT["folds"][str(m["slot"])]["rules"]
        test = d.amp.margins(y["profile"],rules)["two_state"]
        check(math.isclose(test,y["aligned"],abs_tol=1e-7),"Aligned margin")
    else:
        check(y["profile"] is None and y["aligned"] is None,"Missing payload")
    gain,score,errors = (z[k] for k in ("gain","score","errors"))
    check(y["sign"]==(gain is not None) and (gain is None or .3<=gain<=3.),"Gain")
    check((score is None)==(errors is None),"Decoded payload")
    if score is not None:
        check(y["sign"] and abs(score)<=1.00001 and 0<=errors<=128 and
              (errors!=0 or abs(r["oracle"]-score)<1e-7),"Blind score")
    return dict(sign=int(y["sign"]),ecc=int(y["ecc"]),original=int(r["low"]),
                veto=int(r["low_veto"]),aligned=int(r["low"] and y["aligned"]>=0),
                decoded=int(score is not None),exact=int(errors==0),
                band=int(score is not None and score>=a.CUTS["low"] and not r["pc"]),
                high=int(score is not None and score>=a.CUTS["high"] and not r["pc"]))


def summarize(prior,entries):
    units = prior["units"]
    check(a.summarize(units,list(d.GROUPS))==prior["summary"],"Source summaries")
    check(len(entries)==len(units)*len(p.CONDS),"Coverage")
    observations = [(u["id"]["group"],c,validate(u,c,entries[f"{u['id']['uid']}_{c}"]))
                    for u in units for c in p.CONDS]
    summary = {}
    for group in [*d.GROUPS,"all"]:
        table = summary[group] = {}
        for cond,conditions in [*((c,(c,)) for c in p.CONDS),("edits",p.CONDS[1:4]),
                                ("reprompt",p.CONDS[4:])]:
            rows = [r for g,c,r in observations if (g==group or group=="all") and c in conditions]
            table[cond] = dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in rows[0]})
    return summary


def main():
    pin(HERE/"draft_read.py",READ)
    pin(HERE/"draft_band.py",BAND)
    prior = load(HERE/"draft_results8.json",rd.PRIOR)
    entries = {}
    for u in prior["units"]:
        for c in p.CONDS:
            key = f"{u['id']['uid']}_{c}"
            name = key+".json"
            y = json.loads((rd.ROOT/name).read_bytes())
            z = json.loads((HERE/"draft_band"/BAND[:16]/name).read_bytes())
            entries[key] = dict(template=y,band=z)
    summary = summarize(prior,entries)
    run.publish(HERE/"draft_read.json",dict(script=digest(Path(__file__)),prior=rd.PRIOR,
                entries=entries,summary=summary))
    for c,row in summary["all"].items():
        print(c,row)


if __name__=="__main__":
    main()
