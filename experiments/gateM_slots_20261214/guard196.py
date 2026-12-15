"""DCT utility only. Fixed T, its quadratic term and controls on an archived, disjoint panel."""
from hashlib import sha256
from pathlib import Path
import sys,os
import numpy as np

import slots196 as s
from slots196 import ROOT,J,G,I,geo,h,ensure
from analysis import verified
from moments import PLAN

JP = "3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe"
PANEL = "3464c6ad67527ab4a43b57c24a032f560aea21a8e9fba0c0e342e190befb00f7"


def inventory(folder,training,hist):
    doc = verified(folder/"panel.json",PANEL)
    ensure(doc["plan"]==JP,"Stored panel")
    keys = {r["key"] for r in training+hist}
    uids = {r["uid"] for r in training+hist}
    for batch in doc["batches"]:
        for unit in batch["units"]:
            m = unit["id"]
            ensure(m["uid"] not in uids and m["key"] not in keys,"Overlap")
            keys.add(m["key"])
            uids.add(m["uid"])
            for cond,item in unit["arms"]["dct"].items():
                r = item["row"]
                if r["raw"]["accept"]:
                    ensure(cond in h.CONDS[:4] and not r["pc"] and not r["veto"],"Scope")
                    yield dict(uid=m["uid"],condition=cond,rgb=r["rgb"],png=item["png"],score=r["raw"]["score"],
                         root=folder/str(batch["group"])/str(m["slot"]),slot=m["slot"],key=m["key"])


def main(gpu):
    if sys.platform!="linux" or ROOT!=Path("/data/liyanlei/watermark2_exp/gateM_slots_20261214"):
        raise RuntimeError("196 only")
    import fcntl
    os.umask(0o077)
    import run
    run.inspect()
    import probe as p
    for plan,directory in ((verified(ROOT/"plan.json",PLAN),ROOT),(verified(J/"plan.json",JP)["files"],J)):
        for name,pin in plan.items():
            run.pin(directory/name,pin)
    run.pin(ROOT/"moments.py","9b89a8ccf56ce51f93f7e635a545d31a2247673082649c8cdc73ea162881c326")
    tasks = list(inventory(J/JP[:16],s.archive("dev"),s.archive("test")))
    ensure(len(tasks)==24,"Coverage")
    images = [s.image_for(t,p)[0] for t in tasks]
    worker = run.digest(Path(__file__))
    folder = ROOT/worker[:16]
    folder.mkdir(exist_ok=True)
    locks = [(folder/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    ch = c1.make_channel_c1(p.ARM)
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = geo.TIMES
    raw = np.random.Generator(np.random.PCG64(s.SEED)).standard_normal((512,4,16384))
    rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    keys,rows = {},[]
    for t,im in zip(tasks,images,strict=True):
        uid,c = t["uid"],t["condition"]
        if uid not in keys:
            c1.OUT_C1 = t["root"]
            kid = f"draft_four_{t['slot']}"
            run.pin(c1.key_file_path(kid),t["key"])
            keys[uid] = c1.load_existing_key(kid)
        key = keys[uid]
        feat = ms.encode_sscd([im])[0]
        states = p.trajectory(ms,[im])[0]
        v = core.verify_sample_blind(states[-1],key,ch,is_dct_carrier=True,hash_mode="sscd",
                 query_emb=feat,Q_proj=q,veto_before_ecc=True,thresholds_primary={"cut":s.TH})
        ensure(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked"
               and abs(v["score_primary_raw"]-t["score"])<1e-6,"Baseline")
        act,mid,code,real,err = s.sparse(core,ch,key,v)
        z = np.stack([core.latent_to_dct(y) for y in states])
        profile = p.profile(z[[geo.TIMES.index(k) for k in geo.OLD]],real)
        margins = h.replay.margins(profile,rules)
        row = dict(panel="guard",uid=uid,condition=c,rgb=t["rgb"],H=h.late.accepts(True,*margins),
                  early=margins[0],amplitude=margins[1],late=margins[2],semantic=t["score"],split_error=err,
                  **s.read(z,act,mid,code,raw))
        rows.append(row)
        run.publish(folder/f"{uid}_{c}.json",row)
        print(len(rows),uid,c,flush=True)
    path = folder/"guard.json"
    run.publish(path,dict(worker=worker,plan=PLAN,panel=PANEL,rows=rows))
    print("DONE",run.digest(path),flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
