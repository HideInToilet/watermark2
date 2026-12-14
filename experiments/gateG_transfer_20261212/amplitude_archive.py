"""Small-sample replay of independent keys and diagnostic cases in the Gate D archive."""
from pathlib import Path
import json
from freeze import D,F,HERE,load,check,digest,pin
import amplitude as amp
import reprompt_probe as rp
import run

LEDGERS = dict(appd="c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39",
               dct="5b7b8ed898a541badfd3ed35d685b8f1efdf538e50fc41c608a480491600e711")
KEYS = "f8853809f1b8a63e607b7adfa68e9f9c6ec72ac84ccc043497bdd760f5706f35"
FIT = load(HERE/"amplitude_fit.json",rp.FIT)
RULE = FIT["folds"]["all"]["rules"]
GENUINE = amp.b.GENUINE
RP = ("reprompt_sd21","reprompt_sd15")
IMPRINT = "sibling_imprint_s150"
PGD = ("cross_imprint_s150","pgd_2","pgd_4","pgd_8","pgd_12")
SELECTION = (24,46,59,84,90,97)
PANEL = tuple(range(1,128,16))
TARGETS = dict(appd=PGD,dct=(*RP,IMPRINT))


def selected(archive,c):
    group = archive["results"][c]["base"]
    out = [i for i in range(128) if (int(group["mask"],16)>>(127-i))&1]
    check(len(out)==group["post"],"Wrong baseline mask")
    return out


def plan(survivors):
    for arm in LEDGERS:
        for index in PANEL:
            for c in (*GENUINE,"regen_s06","vae_rt",IMPRINT):
                yield "panel",arm,index,c
    for arm in TARGETS:
        for c in TARGETS[arm]:
            for index in survivors[arm][c]:
                yield "failures",arm,index,c
    for index in SELECTION:
        for c in GENUINE:
            yield "paired","dct",index,c


def summarize(rows,survivors):
    check(sorted(set(sum([survivors["dct"][c] for c in RP],[])))==list(SELECTION),"Selection drift")
    check(all(survivors["appd"][c]==[55] for c in PGD),"PGD clusters")
    actual = [(r["group"],r["arm"],r["i"],r["condition"]) for r in rows]
    check(actual==list(plan(survivors)),"Coverage")
    result = {}
    sources = {}
    for r in rows:
        i,c = r["i"],r["condition"]
        check(r["uid"]==sources.setdefault(i,r["uid"]),"UID mismatch")
        check(r["base"]==(r["before"] and not r["flag"]),"Baseline decision")
        check(r["group"]!="failures" or r["base"],"Nonpassing case")
        v = amp.margins(r["profile"],RULE)
        check((v is None and r["margins"] is None) or (v is not None and
               all(abs(v[k]-r["margins"][k])<1e-8 for k in v)),"Incorrect score")
        flags = amp.predictions(r["base"],v)
        check(flags==r["flags"],"Decision")
        name = "edits" if c in GENUINE[1:] else c
        table = result.setdefault(r["group"]+"_"+r["arm"],{})
        out = table.setdefault(name,dict(n=0,missing=0,**dict.fromkeys(flags,0)))
        out["n"] += 1
        out["missing"] += int(r["base"] and v is None)
        for key,flag in flags.items():
            out[key] += int(flag)
    check(len(sources)==len(set(sources.values())),"Repeated source")
    return result


def verify_chain(arm_folder):
    folder = arm_folder/"imprint_live"/"cross_imprint"
    initial = [folder/f"07_{s}.png" for s in ("s150","s151")]
    links = {}
    for c in PGD[1:]:
        eps = c[4:]
        out = arm_folder/f"pgd_eps_{eps}"/"07.png"
        m = json.loads(out.with_suffix(".json").read_bytes())
        p = m["provenance"]
        check(p["block_id"]==3 and p["pos"]==7 and p["source_uid"]==546011 and
              p["cover_uid"]==320632 and p["eps_255"]==int(eps),"PGD identity")
        src, = [image for image in initial if digest(image)==p["imprint_sha256"]]
        pin(out,m["png_sha256"])
        links[c] = dict(source=src.name,source_sha=digest(src),output_sha=digest(out))
    return links


def main():
    run.inspect()
    import probe as p
    import evaluate as e
    import audit_veto as av
    import transfer
    pin(HERE/"amplitude.py",FIT["script"])
    keys = load(D/"confirm_key_digests.json",KEYS)
    check(len(set(keys.values()))==8 and set(keys.values()).isdisjoint(FIT["folds"]["all"]["keys"]),
          "Key overlap")
    ledger = e.original()
    carriers = {"appd":e.APPD,"dct":p.ARM}
    records = {}
    survivors = {}
    for name,loader in (("dct",e.load),("appd",av.spatial)):
        data,hashes = loader(False)
        archive = load(F/(name+"_veto.json"),LEDGERS[name])
        check(hashes==archive["files"],"Features changed")
        records[name] = data
        survivors[name] = {c:selected(archive,c) for c in TARGETS[name]}
    rows = []
    for group,name,i,c in plan(survivors):
        j,pos = divmod(i,16)
        m = ledger[c,carriers[name],"matched92",j,pos]
        obs = records[name]["D",j,c][pos]
        folder = transfer.folder("D",j) if name=="appd" else p.location("D",j)[0]
        entry, = p.inputs(None,folder,"D",c,[pos])
        check(entry[2]==obs["rgb"] and obs["pos"]==pos and m["pos"]==pos,"Image mismatch")
        profile = obs.get("profile")
        v = amp.margins(profile,RULE)
        rows.append(dict(group=group,arm=name,i=i,uid=m["source_uid"],condition=c,
                         rgb=entry[2],profile=profile,before=m["pre_pc_accept"],flag=m["pc_flag"],
                         base=m["post_pc_accept"],margins=v,flags=amp.predictions(m["post_pc_accept"],v)))
    links = verify_chain(transfer.folder("D",3))
    summary = summarize(rows,survivors)
    run.publish(HERE/"amplitude_archive.json",dict(script=digest(Path(__file__)),fit=rp.FIT,keys=keys,
                ledgers=LEDGERS,selected=survivors,pgd=links,summary=summary,rows=rows))
    for k,v in summary.items():
        print(k)
        for cond,s in v.items():
            print(cond,*[s[name] for name in ("n","base","endpoint","last","path","both_raw","numerator",
                                              "two_state","joint","missing")])


if __name__=="__main__":
    main()
