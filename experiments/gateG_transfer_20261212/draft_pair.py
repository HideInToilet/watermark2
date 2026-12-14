"""Paired edits and the archived Gate C Reprompt protocol on first-pass releases."""
import json
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
from PIL import Image

import draft_lock as d
from freeze import HERE,ASSETS,check,digest,pin,load
import run

SOURCE = "f9c312d7d4336d7feed805586d00117ccb140d850640fbed6591460968f314f0"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_pair"/CODE[:16]
ARMS = ("full","projected")
CONDS = ("clean","jpeg25","blur3","erasing25","reprompt_sd21","reprompt_sd15")


def worker(slot,group):
    import fcntl
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin(HERE/"draft_lock.py",SOURCE)
    ident,src,core,c1,ms,key,channel,q,pc,emb,msg,_ = d.initialize(slot,group)
    uid = ident["uid"]
    prompt = load(ASSETS/"protocol.json",d.PROTOCOL)["reprompt_i2p_200"][uid]["prompt"]
    origin = d.ROOT/group/str(slot)
    dest = ROOT/group/str(slot)
    images = []
    parents = []
    for arm in ARMS:
        path = origin/(arm+".json")
        rec = json.loads(path.read_bytes())
        check(rec["identity"]==ident and rec["name"]==arm,"Source mismatch")
        with Image.open(pin(origin/(arm+".png"),rec["png"])) as im:
            image = im.convert("RGB")
        check(sha256(image.tobytes()).hexdigest()==rec["clean"]["rgb"],"RGB mismatch")
        images.append(image)
        parents.append(digest(path))
    # Same plain DDIM50 inversion and native generation as Gate C, with two paired inputs.
    inv = ms.invert_plain_ddim(images,bs=2).astype(np.float32)
    check(inv.shape==(2,4,64,64) and np.isfinite(inv).all(),"Invalid inversion")
    for j,c in enumerate(CONDS[1:],1):
        if c.startswith("reprompt"):
            batch = ms.generate_native([prompt]*2,inv,bs=2,use_sd15=c=="reprompt_sd15")
        else:
            batch = [c1.apply_distortion(im,c,seed=70000+slot*100+ident["pos"]) for im in images]
        for arm,im,parent in zip(ARMS,batch,parents,strict=True):
            name = f"{arm}_{c}"
            png = d.save(dest/(name+".png"),im)
            target = dest/(name+".json")
            meta = dict(identity=ident,code=CODE,parent=parent,arm=arm,condition=c,png=png)
            if target.exists():
                check(json.loads(target.read_bytes())["meta"]==meta,"Checkpoint changed")
                continue
            row,_ = d.evaluate(im,slot,ident["pc_seed"]+j,core,ms,key,channel,q,pc,emb,msg)
            run.publish(target,dict(meta=meta,row=row))
            print("ROW",uid,arm,c,row["score"],row["low"],row["high_veto"],flush=True)
    print("COMPLETE",slot,group,flush=True)


if __name__=="__main__":
    worker(int(sys.argv[1]),sys.argv[2])
