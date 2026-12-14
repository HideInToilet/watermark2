"""Verify all four keys, 96 images and 120 blind decisions in the paired screen."""
from pathlib import Path
from hashlib import sha256
import json
import math
from PIL import Image

import draft_four as f
from draft_four import p,d,a,run,load,pin,digest,check,HERE

WORKER = "d8b4bd7008116752fceaafcec74f92f1caa03b907f33c5f01a93d2ce8f578885"
METHODS = dict(full=("full","raw"),projected=("projected","raw"),band=("projected","band"),
               dct=("dct","raw"),appd=("appd","raw"))


def verify(r,name,seed):
    check(r["seed"]==seed and len(bytes.fromhex(r["rgb"]))==32,"RGB or seed")
    dr = r["drift"]
    check(0<=dr["ham_bits"]<=128 and all(math.isfinite(v) for v in dr.values()),"Drift")
    flag = dr["ham_bits"]>f.DINO_PC if name=="appd" else (
        dr["ham_bits"]>a.PC["ham"] or dr["cos_drift"]>a.PC["cos"])
    check(r["pc"]==flag and (not r["veto"] or (r["sign"] and name=="dct")),"PC or veto")
    check(math.isfinite(r["oracle"]) and (name=="appd" or abs(r["oracle"])<=1.00001),"Oracle")
    check(("band" in r)==(name=="projected"),"Wrong decoder")
    if name=="projected":
        check((r["gain"] is not None)==r["sign"] and
              (not r["sign"] or .3<=r["gain"]<=3),"Blind gain")
    for mode in (("raw","band") if name=="projected" else ("raw",)):
        x = r[mode]
        score,errors = x["score"],x["errors"]
        check((score is None)==(errors is None),"Payload")
        if score is not None:
            check(r["sign"] and 0<=errors<=128 and math.isfinite(score),"Decode")
            check(errors!=0 or abs(score-r["oracle"])<1e-7,"Score mismatch")
        expect = score is not None and score>=f.CUT[name] and not flag and not r["veto"]
        check(x["accept"]==expect,"Verdict")


def summarize(units):
    cfg = f.config()
    check([u["id"]["slot"] for u in units]==list(range(4)),"Missing slot")
    prior = load(HERE/"draft_results8.json",f.audit.rd.PRIOR)
    keys = {u["id"]["key"] for u in units}
    check(len(keys)==4 and not keys.intersection(u["id"]["key"] for u in prior["units"]),"Key reuse")
    for i,u in enumerate(units):
        m = u["id"]
        check(m==f.identity(i,cfg["sources"][i],m["key"]) and len(bytes.fromhex(m["key"]))==32,"Source")
        check(set(u["arms"])==set(f.ARMS),"Arm coverage")
        check(len({v["clean"]["png"] for v in u["arms"].values()})==4,"Duplicate release")
        for name,v in u["arms"].items():
            check(tuple(v)==p.CONDS,"Conditions")
            for j,(c,data) in enumerate(v.items()):
                check(len(bytes.fromhex(data["png"]))==32,"Bad image digest")
                verify(data["row"],name,m["pc_seed"]+j)
    out = {}
    for method,(name,mode) in METHODS.items():
        table = out[method] = {}
        for k,cs in [*((c,(c,)) for c in p.CONDS),("edits",p.CONDS[1:4]),("reprompt",p.CONDS[4:])]:
            obs = [u["arms"][name][c]["row"] for u in units for c in cs]
            table[k] = dict(n=len(obs),sign=sum(r["sign"] for r in obs),
                            decoded=sum(r[mode]["errors"] is not None for r in obs),
                            exact=sum(r[mode]["errors"]==0 for r in obs),
                            veto=sum(r["veto"] for r in obs),pc=sum(r["pc"] for r in obs),
                            pre_pc=sum(f.passes(r[mode]["score"],f.CUT[name],False,r["veto"]) for r in obs),
                            accept=sum(r[mode]["accept"] for r in obs))
    return out


def collect(i):
    import stageC1_confirm100_runner as c1
    root = f.ROOT/str(i)
    m = json.loads((root/"id.json").read_bytes())
    pin(root/f"keys/draft_four_{i}.pkl",m["key"])
    receipt = json.loads((root/"done.json").read_bytes())
    check(receipt["id"]==m and len(receipt["files"])==24,"Incomplete")
    arms = {}
    for name in f.ARMS:
        v = arms[name] = {}
        for c in p.CONDS:
            tag = name+"_"+c
            doc = load(root/(tag+".json"),receipt["files"][tag])
            check((doc["id"],doc["arm"],doc["condition"])==(m,name,c),"Image assignment")
            with Image.open(pin(root/(tag+".png"),doc["png"])) as src:
                im = src.convert("RGB")
            check(sha256(im.tobytes()).hexdigest()==doc["row"]["rgb"],"Verification RGB")
            if c=="clean":
                clean = im
            elif c in p.CONDS[1:4]:
                check(c1.apply_distortion(clean,c,seed=m["edit_seed"]).tobytes()==im.tobytes(),"Edit replay")
            v[c] = dict(png=doc["png"],row=doc["row"],sha=receipt["files"][tag])
    return dict(id=m,arms=arms,receipt=digest(root/"done.json"),
                drafts={k:digest(root/(k+"_draft.png")) for k in ("spatial","dct")})


if __name__=="__main__":
    pin(HERE/"draft_four.py",WORKER)
    run.inspect()
    units = [collect(i) for i in range(4)]
    summary = summarize(units)
    run.publish(HERE/"draft_four.json",dict(audit=digest(Path(__file__)),worker=WORKER,cuts=f.CUT,
                                           units=units,summary=summary))
    for name,t in summary.items():
        print(name,[r["accept"] for r in t.values()])
