"""Verify both sides of paired Imprint and retain dependence between checkpoints."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import audit
from freeze import HERE, check, digest, load, pin

PROGRAM = "b4eb140f63271ab35f2c1aa7eab6bcd8d9ed25a9ae81b4a9828bc42f85c86d99"
BINDING = "163e5f12d2838ba9128acf3abb99535ce37840fc3a6f2882bec982b680c93406"
SCREEN = "736f46c9f4a61f63f0aaea7288273bf4c645fc156b3f26160184aa5461ad2019"
CASES = (7,17,23)
CONDITIONS = ("clean","s150","s151")
ARM = "tripwire_appD_dinov2_128"
TH = 25.30360835826584
PC = 9.120000000000061


def paired_upper(passes_new,union_size,alpha=.05):
    """Conservative risk-ratio bound for independent pairs, without nested decisions."""
    check(type(passes_new) is int and type(union_size) is int and 0<alpha<1,"Invalid inputs")
    u = audit.upper(passes_new,union_size,alpha)
    return None if u is None or u>=1 else u/(1-u)


def read(path):
    return json.loads(path.read_bytes())


def verify_files(i,entry):
    from PIL import Image
    root = HERE/"paired_imprint"/PROGRAM[:16]/str(i)
    old = HERE/audit.PLAN[:16]/"confirm"/str(i)
    src = load(old/"result.json",entry["source_sha"])
    check(entry["key_sha"]==src["identity"]["key_sha"],"Key drift")
    check(read(root/"pair.json")=={k:v for k,v in entry.items() if k not in
          ("seconds","rows","fidelity","old_fidelity")},"Wrong pair")
    provenance = []
    for side,base,label,fid in (("before",old,"original","old_fidelity"),("after",root,"projected","fidelity")):
        bid = 6000+i
        pin(base/f"keys/confirm_block_{bid}.pkl",entry["key_sha"])
        block = base/f"confirm100/block_{bid}"
        arm = block/"arms"/ARM
        pin(block/"siblings/00.png",entry["sibling"])
        folder = arm/"imprint_live/sibling_imprint"
        rec = read(folder/"imprint_fidelity.json")
        check((rec["arm"],rec["block_id"],rec["stratum"],rec["pos_list"],rec["rows"])==
              (ARM,bid,"sibling_imprint",[0],[entry[fid]]),"Fidelity mismatch")
        check(rec["provenance"]["key_sha256"]==entry["key_sha"],"Fidelity key mismatch")
        provenance.append(rec["provenance"])
        for c in CONDITIONS:
            path = (pin(arm/"images/00.png",entry[label]) if c=="clean" else
                    pin(folder/f"00_{c}.png",entry[fid]["sha256_"+c]))
            with Image.open(path) as im:
                check(sha256(im.convert("RGB").tobytes()).hexdigest()==entry["rows"][c][side]["rgb"],
                      "RGB mismatch")
            check(src["rows"][c]==entry["rows"][c]["before"],"Source record drift")
    check(provenance[0]==provenance[1],"Attack provenance drift")
    return provenance[0]


def replay(entries):
    pin(HERE/"paired_imprint.py",PROGRAM)
    plan = load(HERE/"plan.json",audit.PLAN)
    ref = {r["index"]:r for r in load(HERE/"binding_audit.json",BINDING)["projected"]}
    units = {r["index"]:r for r in load(HERE/"screen23.json",SCREEN)["units"]}
    check(tuple(x["index"] for x in entries)==CASES,"Coverage")
    check(len({x["key_sha"] for x in entries})==len(CASES),"Key reused")
    pairs = []
    counts = {c:Counter() for c in CONDITIONS}
    for entry in entries:
        i = entry["index"]
        check(entry["plan"]==audit.PLAN and entry["audit"]==BINDING and entry["script"]==PROGRAM,
              "Script drift")
        check(ref[i]["source_sha"]==entry["source_sha"]==units[i]["sha"],"Wrong source")
        target = ref[i]["rows"]["projected"]
        check(target["png"]==entry["projected"]!=entry["original"],"Wrong target")
        check(set(entry["rows"])==set(CONDITIONS),"Missing checkpoint")
        for c in CONDITIONS:
            d = {}
            for side,fid in (("before","old_fidelity"),("after","fidelity")):
                r = entry["rows"][c][side]
                check(r["pc_seed"]==900000+20*(6000+i)+audit.CONDITIONS.index(c),"Wrong PC seed")
                decision = audit.replay(r,plan["rule"],TH,PC)
                if side=="before":
                    check(all(decision[k]==v for k,v in units[i]["decisions"][c].items()),"Screen drift")
                score = r["scores"].get("two_state")
                d[side] = dict(base=r["base"],veto=decision["source_only"],target_cut=r["new"],
                               geometry=score,semantic=r["semantic"],pc=r["pc_flag"],raw=r["raw"])
                if c!="clean":
                    f = entry[fid]
                    check(f["pos"]==0 and f["source_uid"]==plan["cohorts"]["confirm"][i]["uid"],"Wrong UID")
                    for metric in ("lpips","psnr","post_loss"):
                        v = f[metric+"_"+c]
                        check(isfinite(v) and v>=0,"Fidelity invalid")
                        d[side][metric] = v
                for m in ("base","veto","target_cut"):
                    counts[c][side+"_"+m] += int(d[side][m])
            if c!="clean":
                check(entry["old_fidelity"]["sha256_"+c]!=entry["fidelity"]["sha256_"+c],"Stale attack")
            else:
                d["clean_replay_agrees"] = d["after"]["veto"]==target["blind"]["accepted"]
            pairs.append(dict(index=i,condition=c,**d))
    return dict(pairs=pairs,counts={k:dict(v) for k,v in counts.items()})


def main():
    import run
    run.inspect()
    files = [HERE/"paired_imprint"/PROGRAM[:16]/str(i)/"result.json" for i in CASES]
    records = [read(f) for f in files]
    packet = dict(script=digest(Path(__file__)),files=[digest(f) for f in files],
                  provenance=[verify_files(r["index"],r) for r in records],records=records,
                  summary=replay(records))
    run.publish(HERE/"paired_imprint.json",packet)
    print(json.dumps(packet["summary"],ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
