"""Separate historical panels. Evaluate held-out keys and repeated cases."""
from pathlib import Path
import json
import numpy as np
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import archive196 as k


def evaluate(panel):
    d = json.loads((ROOT/(panel+".json")).read_bytes())
    for name,key in [("protocol.md","protocol"),("archive196.py","worker")]:
        k.a.ensure(k.sha256((ROOT/name).read_bytes()).hexdigest()==d[key],key)
    align = {(t["identity"]["uid"],t["identity"]["condition"]):t for t in k.h.replay.load(panel)["rows"]
             if t["base"] and t["identity"]["condition"] in k.h.CONDS}
    cal = k.training()
    rows = d["rows"]
    folds = k.h.replay.load("amplitude_fit")["folds"]
    for r in rows:
        t = align.pop((r["uid"],r["condition"]))
        block = t["identity"]["block"]
        k.a.ensure(block==r["block"] and r["rgb"]==t["rgb"],"Archive")
        m = k.h.replay.margins(t["profile"],folds[str(block)]["rules"])
        k.a.ensure(r["H"]==k.h.late.accepts(True,*m),"History")
        f,c = cal[block]
        norm = f(np.asarray(r["code"]))[0]
        k.a.ensure(abs(norm-r["V"])<1e-10 and abs(r["cut"]-c[0])<1e-10,"Held fit")
        k.a.ensure(r["V_only"]==(r["V"]>=r["cut"]) and r["stacked"]==(r["H"] and r["V_only"]),"Stack")
    k.a.ensure(not align,"Missing row")
    attack = np.array([r["condition"].startswith("reprompt") for r in rows])
    controls = np.array([r["control_pass"] for r in rows])
    h = np.array([r["H"] for r in rows])
    k.a.ensure(controls.shape==(len(rows),512) and controls.dtype==bool,"Random")
    r = controls & h[:,None]
    success = ((~r[~attack]).sum(axis=0)==0)&(r[attack].sum(axis=0)==0)
    table = {}
    for typ in ("base","H","V_only","stacked"):
        passed = np.array([x.get(typ,True) for x in rows])
        table[typ] = dict(normal=int(passed[~attack].sum()),survive=int(passed[attack].sum()),
                          by_condition={cond:sum(x.get(typ,True) for x in rows if x["condition"]==cond)
                                        for cond in k.h.CONDS})
    return dict(table=table,random_success=int(success.sum()),
                survivors_or_losses=[{k:v for k,v in t.items() if k not in ("control_pass","code","rgb")}
                    for t,forged in zip(rows,attack) if (forged and t["H"]) or (not forged and not t["stacked"])])


if __name__=="__main__":
    doc = {k:evaluate(k) for k in ("full_panel","reprompt_challenge")}
    with (ROOT/"results.json").open("x") as f:
        json.dump(doc,f,allow_nan=False,indent=2)
    for name,t in doc.items():
        print(name,[(k,v["normal"],v["survive"]) for k,v in t["table"].items()], t["random_success"])
        print(t["survivors_or_losses"])
