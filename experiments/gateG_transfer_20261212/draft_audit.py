"""Verify all first-pass releases, condition files and paired decisions."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import json
import math
import sys
import numpy as np
from PIL import Image

import draft_lock as d
import draft_pair as p
import run
from freeze import HERE,check,digest,pin,load

PAIR = "554df429b101b57074df0b49b0876d2a51c45846c0aa0173d4783c8675459f10"
POINTS = ("low","low_veto","high","high_veto")
CUTS = dict(low=d.ra.TH,high=d.STRONG)
PC = dict(ham=21.02000000000001,cos=0.07719508603998085)


def verify(row,slot,seed):
    check(row["seed"]==seed and len(bytes.fromhex(row["rgb"]))==32,"Seed or RGB")
    dr = row["drift"]
    check(all(math.isfinite(s) for s in dr.values()) and
          row["pc"]==(dr["ham_bits"]>PC["ham"] or dr["cos_drift"]>PC["cos"]),"PC decision")
    check(row["eligible"]==(row["profile"] is not None)==(row["score"] is not None),"Feature eligibility")
    check(0<=row["hash_errors"]<=128 and -1.00001<=row["draft_cos"]<=1.00001 and
          abs(row["oracle"])<=1.00001,"Draft diagnostics")
    margins = d.amp.margins(row["profile"],d.ra.FIT["folds"][str(slot)]["rules"])
    if row["eligible"]:
        check(math.isfinite(row["score"]) and all(math.isclose(v,row["margins"][k],abs_tol=1e-7)
              for k,v in margins.items()),"Blind scores")
        check(row["bit_errors"] is not None and 0<=row["bit_errors"]<=128,"Decoded bits")
        if row["bit_errors"]==0:
            check(abs(row["score"]-row["oracle"])<1e-7,"Blind vs oracle")
    else:
        check(row["margins"] is None,"Invalid features")
    for name,t in CUTS.items():
        base = row["eligible"] and row["score"]>=t and not row["pc"]
        check(row[name]==base and row[name+"_veto"]==(base and margins["two_state"]>=0),"Decision drift")


def stats(rows):
    return dict(n=len(rows),eligible=sum(r["eligible"] for r in rows),
                exact=sum(r["bit_errors"]==0 for r in rows),flagged=sum(r["pc"] for r in rows),
                draft_cos=mean(r["draft_cos"] for r in rows),oracle=mean(r["oracle"] for r in rows),
                hash_errors=mean(r["hash_errors"] for r in rows),**{k:sum(r[k] for r in rows) for k in POINTS})


def summarize(units,groups):
    check([(u["id"]["group"],u["id"]["slot"]) for u in units]==[(g,i) for g in groups for i in range(4)],
          "Coverage")
    check(len({u["id"]["uid"] for u in units})==len(units),"Duplicate source")
    check(len({u["id"]["key"] for u in units})==4,"Key sharing")
    for u in units:
        m = u["id"]
        i = m["slot"]
        pos = d.GROUPS[m["group"]][i]
        check(m["pos"]==pos and m["uid"]==50+10*i+(100 if pos else 0)
              and m["pc_seed"]==1600000+1000*i+pos*10,"Source")
        check(m["code"]==p.SOURCE and m["panel"]==d.PANEL and m["protocol"]==d.PROTOCOL
              and m["fit"]==d.rp.FIT and m["key"] not in d.ra.FIT["folds"][str(i)]["keys"],"Identity")
        variants = u["variants"]
        check(set(variants)==set(d.VARIANTS),"Missing variant")
        full,matched,proj = (variants[k] for k in d.VARIANTS)
        check(full["energy"]>proj["energy"]>0 and abs(proj["low_energy"])<1.e-10 and
              math.isclose(full["energy"]-full["low_energy"],proj["energy"],rel_tol=1e-10) and
              math.isclose(matched["energy"],proj["energy"],rel_tol=1e-10),"Energy mismatch")
        check(len({v["png"] for v in variants.values()})==3,"Duplicate release")
        for arm,v in variants.items():
            check(tuple(v["rows"])==(p.CONDS if arm in p.ARMS else ("clean",)),"Missing condition")
            for j,row in enumerate(v["rows"].values()):
                verify(row,i,m["pc_seed"]+j)
    out = {}
    for group in [*groups,"all"]:
        sub = [u for u in units if group=="all" or u["id"]["group"]==group]
        table = out[group] = {}
        for arm in d.VARIANTS:
            row = table[arm] = {}
            for c in sub[0]["variants"][arm]["rows"]:
                row[c] = stats([u["variants"][arm]["rows"][c] for u in sub])
            if arm in p.ARMS:
                for k,cs in (("edits",p.CONDS[1:4]),("reprompt",p.CONDS[4:])):
                    row[k] = stats([u["variants"][arm]["rows"][c] for u in sub for c in cs])
    return out


def take(group,slot):
    m,_,folder,_,pc = d.config(slot,group)
    check(pc["sscd_cos_drift_q99"]==PC["cos"] and pc["sscd_q128_ham_q99"]==PC["ham"],"PC parameters")
    origin = d.ROOT/group/str(slot)
    work = p.ROOT/group/str(slot)
    variants = {}
    for arm in d.VARIANTS:
        path = origin/(arm+".json")
        rec = json.loads(path.read_bytes())
        check(rec["name"]==arm and rec["identity"]==m,"Release identity")
        parent = digest(path)
        with Image.open(pin(origin/(arm+".png"),rec["png"])) as image:
            clean = image.convert("RGB")
        check(sha256(clean.tobytes()).hexdigest()==rec["clean"]["rgb"],"Release mismatch")
        v = variants[arm] = dict(png=rec["png"],file=parent,energy=rec["energy"],low_energy=rec["low_energy"],
                                 rows=dict(clean=rec["clean"]),evidence={})
        if arm not in p.ARMS:
            continue
        import stageC1_confirm100_runner as c1
        for c in p.CONDS[1:]:
            prefix = work/f"{arm}_{c}"
            meta_path = prefix.with_suffix(".json")
            data = json.loads(meta_path.read_bytes())
            png = prefix.with_suffix(".png")
            check(data["meta"]==dict(identity=m,code=PAIR,parent=parent,arm=arm,condition=c,png=digest(png)),
                  "Wrong parent or condition")
            with Image.open(png) as im:
                rgb = im.convert("RGB").tobytes()
            if c in p.CONDS[1:4]:
                expected = c1.apply_distortion(clean,c,seed=70000+slot*100+m["pos"])
                check(expected.tobytes()==rgb,"Edit drift")
            check(sha256(rgb).hexdigest()==data["row"]["rgb"],"Evaluation RGB mismatch")
            v["rows"][c] = data["row"]
            v["evidence"][c] = dict(file=digest(meta_path),png=digest(png))
    return dict(id=m,variants=variants)


def main(groups):
    pin(HERE/"draft_pair.py",PAIR)
    pin(HERE/"draft_lock.py",p.SOURCE)
    run.inspect()
    units = [take(g,i) for g in groups for i in range(4)]
    summary = summarize(units,groups)
    doc = dict(script=digest(Path(__file__)),paired=PAIR,points=CUTS,pc=PC,units=units,summary=summary)
    run.publish(HERE/f"draft_results{len(units)}.json",doc)
    for group,arms in summary.items():
        for arm,table in arms.items():
            print(group,arm,round(table["clean"]["draft_cos"],3),round(table["clean"]["oracle"],3),
                  {k:[row[m] for m in POINTS] for k,row in table.items() if k in ("clean","edits","reprompt")})


if __name__=="__main__":
    main(list(d.GROUPS) if sys.argv[1]=="both" else ["diagnostic"])
