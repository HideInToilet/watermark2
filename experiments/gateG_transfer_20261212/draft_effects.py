"""Separate the effects of payload recovery, semantic cut and purification on fixed RGB."""
from pathlib import Path
import json
import draft_next as n
from draft_next import f,p,load,HERE,check,digest
import draft_balance as b

SECOND = "054dc5a186b8834c1672bc382aa3f4020a14fe72932c1bb4c3ee2c6903a7dced"


def effects(units,threshold,pc):
    rows = {}
    for k,conditions in (("clean",p.CONDS[:1]),("edits",p.CONDS[1:4]),("reprompt",p.CONDS[4:])):
        groups = {key:[] for key in ("no_sign","no_payload","semantic","both","pc","pass")}
        for u in units:
            for c in conditions:
                r = u["arms"]["projected"][c]["row"]
                score = r["band"]["score"]
                flag = pc and r["pc"]
                if not r["sign"]:
                    tag = "no_sign"
                elif score is None:
                    tag = "no_payload"
                elif score<threshold:
                    tag = "both" if flag else "semantic"
                else:
                    tag = "pc" if flag else "pass"
                check((tag=="pass")==f.passes(score,threshold,flag),"Classification")
                groups[tag].append([u["id"]["uid"],c])
        rows[k] = groups
    return rows


def report():
    first = load(HERE/"draft_four.json",b.PRIOR)
    second = load(HERE/"draft_next.json",SECOND)
    check(n.a.summarize(first["units"])==first["summary"] and n.verify(second["units"])==second,"Replay")
    cuts = dict(old=f.CUT["projected"],fixed=n.plan()["cut"])
    data = {}
    for batch,doc in (("first",first),("second",second)):
        data[batch] = {}
        for name,t in cuts.items():
            for pc in (True,False):
                key = name if pc else name+"_without_pc"
                cells = effects(doc["units"],t,pc)
                if pc and t==doc["cuts"]["projected"]:
                    for k,groups in cells.items():
                        check(len(groups["pass"])==doc["summary"]["band"][k]["accept"],"Raw count")
                data[batch][key] = cells
    return dict(script=digest(Path(__file__)),first=b.PRIOR,second=SECOND,cuts=cuts,panels=data)


if __name__=="__main__":
    data = report()
    dest = HERE/"draft_effects.json"
    if dest.exists():
        check(data==json.loads(dest.read_bytes()),"Results changed")
    else:
        with dest.open("x",encoding="utf-8",newline="\n") as fp:
            json.dump(data,fp,indent=2)
    print(digest(dest))
    for k,panel in data["panels"].items():
        for rule,cells in panel.items():
            print(k,rule,[len(r["pass"]) for r in cells.values()])
