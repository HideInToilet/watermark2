"""Issuer-only rule. Read the encoded message, never a verification decision."""
from pathlib import Path

import numpy as np
from PIL import Image

import run
import confirm
from freeze import HERE,check,digest,load,pin
from paired_audit import SCREEN,BINDING


def consistency(core,pj,message,query):
    _,value,valid = core.score_tripwire_weighted_llr(message,query,pj)
    check(valid and np.isfinite(value),"Invalid issuer score")
    return float(value)


def main():
    import fcntl
    plan,th,_ = run.inspect()
    uuid = confirm.authorized(0)
    lock = (confirm.ROOT/"worker-0.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(0,uuid),"GPU busy")
    core,c1 = run.bind(0)
    import panel
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    projection = {r["index"]:r for r in load(HERE/"binding_audit.json",BINDING)["projected"]}
    rows = []
    for unit in load(HERE/"screen23.json",SCREEN)["units"]:
        i = unit["index"]
        root = confirm.ROOT/"confirm"/str(i)
        doc = load(root/"result.json",unit["sha"])
        bid = 6000+i
        arm = root/f"confirm100/block_{bid}/arms"/run.ARM
        with np.load(arm/"rel_features.npz") as data:
            message = data["h_true"][0]
        original = doc["release"]["clean"]
        with Image.open(pin(arm/"images/00.png",original)) as src:
            query = ms.encode_dinov2_128([src.convert("RGB")])[0]
        score = consistency(core,pj,message,query)
        r = dict(index=i,sha=unit["sha"],original=original,score=score,trigger=score<th)
        if r["trigger"] and i in projection:
            ref = projection[i]
            proj = ref["rows"]["projected"]
            path = HERE/"projected4"/ref["script"][:16]/str(i)/"projected.png"
            with Image.open(pin(path,proj["png"])) as src:
                new = ms.encode_dinov2_128([src.convert("RGB")])[0]
            retry = consistency(core,pj,query,new)
            check(abs(retry-proj["known_score"])<1e-6,"Score drift")
            r.update(retry=retry,png=proj["png"])
        rows.append(r)
        print(i,score,r["trigger"],flush=True)
    run.publish(HERE/"trigger.json",dict(script=digest(Path(__file__)),plan=run.PLAN,
                threshold=th,screen=SCREEN,rows=rows))


if __name__=="__main__":
    main()
