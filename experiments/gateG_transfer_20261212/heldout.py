"""Eight archived SD 2.1 AppD sources outside Gate F training positions, on 196."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
import run
from freeze import BASE, HERE, F, check, digest, pin, load
import two_state as ts

C = BASE/"gateC/stageC1_confirm100"
MANIFEST = "68e9334ab5c435d99f1d2030392fa5113bb0352366bf5e500c84c5c1296d745c"
CAL = "379e86828b99c3d858b19699793530d5a8df530653b4d3b169853d2e3ffabc85"
COHORT = "1c53c7f28d979508ea45fe5d540bf1f217683669448bea56618d0a77ff3cd2d6"
MID = "7c589e8dea1fab418cc84731b3a94b9c46d8ce9f5535c9c9f11c46483d1a53cd"
FIT = "9cb5c9eab05d29e619312823e2775f40e2f7d1fdd5f6f5c32149cb366f545d99"
CODE = "79501ef137c1395575aed3d25c301acc223b8a65ecd0d4fb5de94e74f1412ca7"
POSITIONS = (4,14)
GENUINE = ("clean","jpeg25","blur3","erasing25")
ATTACK = {"s150":"sibling_imprint_s150","s151":"sibling_imprint_s151","cross":"cross_imprint_s150"}
CONDITIONS = (*GENUINE,*ATTACK)
SCRIPT = digest(Path(__file__))
WORK = HERE/"heldout"/SCRIPT[:16]


def inventory(block):
    import probe as p
    check(block in range(4) and p.C==C,"Wrong block")
    pin(HERE/"run.py",CODE)
    pin(HERE/"two_state.py","886662d72eb8047e0956c7222d8980c90139f0999691c7bdff4c984b41d10fcf")
    pin(HERE/"benign_fit.json",FIT)
    mid = load(HERE/"midpoint.json",MID)
    check(mid["clean_min"]==ts.CUTOFF and mid["cutoff"]==14.625536936004384,"Threshold drift")
    manifest = load(BASE/"gateC_assets/protocol/gateC_manifest_v1.json",MANIFEST)
    ids = manifest["splits"]["confirm100_blocks"][block]["indices"]
    pin(C/"cal50_frozen_thresholds.json",CAL)
    cohort = load(C/"confirm100/expected_imprint_cohort.json",COHORT)
    used = cohort["arms"][p.ARM]["pos_list"]
    check(used==[0,1,2,3,10,11,12,13] and set(used).isdisjoint(POSITIONS),"Training overlap")
    root = C/f"confirm100/block_{block}/arms"/run.ARM
    key = p.location("C",block)[1]
    meta = json.loads((root/"prep_meta.json").read_bytes())
    check(meta["arm"]==run.ARM and meta["block_id"]==block,"Metadata")
    for pos in POSITIONS:
        image = meta["rows"][pos]
        uid = ids[pos]
        check((image["source_uid"],image["pos"],image["dataset"])==
              (uid,pos,"COCO" if pos==4 else "SDP"),"Identity")
        orig = pin(root/f"images/{pos:02d}.png",image["png_sha256"])
        for j,c in enumerate(CONDITIONS):
            fid = None
            path = orig
            if c in ATTACK:
                group,step = ATTACK[c].rsplit("_",1)
                folder = root/"imprint_live"/group
                src = folder/"imprint_fidelity.json"
                rec = json.loads(src.read_bytes())
                prov = rec["provenance"]
                check((rec["arm"],rec["block_id"],rec["stratum"],prov["manifest_sha256"],
                       prov["cal_sha256"],prov["key_sha256"])==
                      (run.ARM,block,group,MANIFEST,CAL,digest(key)),"Imprint provenance")
                f, = [r for r in rec["rows"] if r["pos"]==pos]
                check(f["source_uid"]==uid and f["dataset"]==image["dataset"],"Wrong forgery")
                path = pin(folder/f"{pos:02d}_{step}.png",f["sha256_"+step])
                fid = dict(lpips=f["lpips_"+step],psnr=f["psnr_"+step],file=digest(src))
            ident = dict(block=block,pos=pos,source=uid,dataset=image["dataset"],condition=c,
                         sha=digest(path),clean_sha=digest(orig),key_sha=digest(key),script=SCRIPT,
                         fit=FIT,mid=MID,plan=ts.PLAN,pc_seed=1500000+block*1000+pos*10+j,
                         edit_seed=70000+block*100+pos if c in GENUINE[1:] else None,quality=fid)
            yield ident,path,key,WORK/f"{block}_{pos}_{c}.json"


def worker(block,dry):
    import fcntl
    lock = (HERE/ts.PLAN[:16]/f"worker-{block}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan,th,pc = run.inspect()
    import panel
    tasks = list(inventory(block))
    print("READY",block,len(tasks),SCRIPT,flush=True)
    if dry:
        return
    core,c1 = run.bind(block)
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    channel = c1.make_channel_c1(run.ARM)
    key = core.BlindGSPP.load(tasks[0][2],use_fast_gf2=True)
    for ident,path,_,dest in tasks:
        with Image.open(pin(path,ident["sha"])) as src:
            image = src.convert("RGB")
        if ident["edit_seed"] is not None:
            image = c1.apply_distortion(image,ident["condition"],seed=ident["edit_seed"])
        rgb = sha256(image.tobytes()).hexdigest()
        if dest.exists():
            prev = json.loads(dest.read_bytes())
            check(prev["identity"]==ident and prev["rgb"]==rgb,"Resume drift")
            continue
        row = run.evaluate(ms,core,c1,key,channel,image,pj,th,pc,plan["rule"],ident["pc_seed"])
        run.publish(dest,dict(identity=ident,rgb=rgb,row=row))
        print("DONE",ident["pos"],ident["condition"],flush=True)
    print("COMPLETE",block,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dry":
        for slot in range(4):
            worker(slot,True)
    else:
        worker(int(sys.argv[1]),False)
