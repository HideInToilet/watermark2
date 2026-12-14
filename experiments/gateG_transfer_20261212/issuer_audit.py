"""Replay the pre-verification issuer decision and tabulate paired binary outcomes."""
import json
from pathlib import Path
from hashlib import sha256

import audit
import paired_audit as pa
import fresh8
from freeze import HERE,check,digest,load,pin
import two_state

FRESH = "2dbd5e2850587a38c11e9bd06f34402c039427a59207f55585813b420b0ada91"
TRIGGERS = "967aba9487ea770c0907fd28ec8a6e071dada08d8f46f44d819f617f8889eb3a"
CHANGED = "3af2e1d880432854383c236dd0c6bf932aeb7d5176de32b7159584b3cb25cfea"
EDITS = "cd1d8a0cfcdb324b4de464f83d8e9504ead3242423ae73e7b41582399b14a267"
ARMS = ("original","veto","issuer","joint")


def decisions(before,after):
    return dict(zip(ARMS,(*before,*after),strict=True))


def counts(units,conditions):
    def total(group):
        rows = [r["decisions"][k] for r in units for k in group]
        return dict(n=len(rows),**{a:sum(r[a] for r in rows) for a in ARMS},
                    gained=sum(r["joint"] and not r["original"] for r in rows),
                    lost=sum(r["original"] and not r["joint"] for r in rows))
    summary = {c:total([c]) for c in conditions}
    if set(audit.EDITS)<=set(conditions):
        summary["dist9"] = total(audit.EDITS)
    return dict(triggered=[r["index"] for r in units if r["trigger"]],
                changed=[r["index"] for r in units if r["changed"]],totals=summary,units=units)


def retrospective():
    a = load(HERE/"trigger.json",TRIGGERS)
    check(a["threshold"]==pa.TH and a["script"]==digest(HERE/"trigger.py")==fresh8.TRIGGER and
          a["plan"]==audit.PLAN and a["screen"]==pa.SCREEN,"Trigger provenance")
    archive = load(HERE/"screen23.json",pa.SCREEN)["units"]
    p = load(HERE/"paired_imprint.json",CHANGED)
    check(pa.replay(p["records"])==p["summary"],"Pair replay mismatch")
    pairs = {(r["index"],r["condition"]):r for r in p["summary"]["pairs"]}
    attacks = {r["index"]:r for r in p["records"]}
    edits = {r["index"]:r for r in load(HERE/"projected_edits.json",EDITS)}
    units = []
    for old,r in zip(archive,a["rows"],strict=True):
        i = r["index"]
        check(old["index"]==i and old["sha"]==r["sha"] and r["trigger"]==(r["score"]<pa.TH),"Old identity")
        change,retry = fresh8.select(r["score"],pa.TH,lambda:r["retry"])
        if change:
            check(r["png"]==attacks[i]["projected"]==edits[i]["png"] and
                  r["original"]==attacks[i]["original"],"Mixed releases")
        rows = {}
        for c in audit.CONDITIONS:
            b = old["decisions"][c]
            before = (b["base"],b["source_only"])
            after = before
            if change and c in audit.EDITS:
                now = edits[i]["rows"][c]["after"]
                base = now["eligible"] and now["semantic"]>=pa.TH and not now["pc_flag"]
                check((base and now["geometry"]>=two_state.CUTOFF)==now["accepted"],"Bad edit")
                after = (base,now["accepted"])
            elif change:
                now = pairs[i,c]["after"]
                after = (now["base"],now["veto"])
            rows[c] = decisions(before,after)
        units.append(dict(index=i,trigger=retry is not None,changed=change,decisions=rows))
    return counts(units,audit.CONDITIONS)


def prospective(records):
    pin(HERE/"fresh8.py",FRESH)
    plan = load(HERE/"plan.json",audit.PLAN)
    check(tuple(r["identity"]["index"] for r in records)==fresh8.IDS,"Missing or duplicate unit")
    check(len({r["identity"]["key_sha"] for r in records})==8,"Repeated key")
    units = []
    for r in records:
        meta = r["identity"]
        i = meta["index"]
        check(meta==dict(index=i,slot=i%4,uid=plan["cohorts"]["confirm"][i]["uid"],key_sha=meta["key_sha"],
                         seed=2026120800+6000+i,script=FRESH,trigger=fresh8.TRIGGER,
                         projection=fresh8.PROJ,plan=audit.PLAN,threshold=pa.TH),"Identity mismatch")
        changed,retry = fresh8.select(r["initial"],pa.TH,lambda:r["retry"])
        check((changed,retry)==(r["changed"],r["retry"]),"Wrong selection")
        check(set(r["files"])==set(r["rows"])==({"original","candidate"} if retry is not None
              else {"original"}),"Missing candidate")
        results = {}
        for k,group in r["rows"].items():
            check(set(group)==set(fresh8.CONDITIONS),"Missing condition")
            results[k] = {}
            for c,v in group.items():
                check(v["pc_seed"]==900000+20*(6000+i)+audit.CONDITIONS.index(c),"Seed drift")
                d = audit.replay(v,plan["rule"],pa.TH,pa.PC)
                results[k][c] = (d["base"],d["source_only"])
        out = {c:decisions(results["original"][c],results["candidate" if changed else "original"][c])
               for c in fresh8.CONDITIONS}
        units.append(dict(index=i,trigger=retry is not None,changed=changed,decisions=out))
    return counts(units,fresh8.CONDITIONS)


def collect():
    from PIL import Image
    import run
    run.inspect()
    prior = {digest(p) for p in (HERE/audit.PLAN[:16]).glob("*/*/keys/*.pkl")}
    records = []
    for i in fresh8.IDS:
        root = HERE/"fresh8"/str(i)
        r = pa.read(root/"result.json")
        check(pa.read(root/"identity.json")==r["identity"] and
              pa.read(root/"selection.json")=={k:v for k,v in r.items() if k!="rows"},"Selection changed")
        key = r["identity"]["key_sha"]
        check(key not in prior,"Reused earlier key")
        pin(root/f"keys/confirm_block_{6000+i}.pkl",key)
        for k,sha in r["files"].items():
            with Image.open(pin(root/(k+".png"),sha)) as img:
                check(sha256(img.convert("RGB").tobytes()).hexdigest()==r["rows"][k]["clean"]["rgb"],"Image drift")
        records.append(r)
    run.publish(HERE/"issuer.json",dict(script=digest(Path(__file__)),records=records,
                archive=retrospective(),fresh=prospective(records)))


if __name__=="__main__":
    collect()
