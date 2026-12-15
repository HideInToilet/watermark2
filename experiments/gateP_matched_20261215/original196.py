"""Match the full-template control bank to the native production precision on the transfer panel."""
import os,sys,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import measure as m
from measure import ROOT,O,N,J,G,n,o,field,g,c,ensure,verified

PLAN = "7535d0425c092d91ae4a3933e6ff037aec9f9826af21fc5f0a8dec1ef321fcc2"


def main(gpu):
    ensure(sys.platform=="linux" and ROOT==Path("/data/liyanlei/watermark2_exp/gateP_matched_20261215"),"196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    for folder,items in ((ROOT,verified(ROOT/"plan.json",PLAN)),(O,verified(O/"plan.json",m.OPLAN)),
                         (N,verified(N/"plan.json",o.NPIN)),(J,verified(J/"plan.json",field.JP)["files"])):
        for k,v in items.items():
            ensure(c.digest(folder/k)==v,k)
    import run
    run.inspect()
    import probe as p
    archive=verified(J/field.JP[:16]/"blind_all.json","369bd0b3871a4f567e6e010a0b8a50761844f71426ef5b52b29a2c2afc34671a")
    refs={r["png"]:r for r in archive["rows"] if r["base"]}
    tasks=list(field.panel("transfer",p))
    ensure(len(refs)==len(tasks)==23,"Archive")
    for task,_ in tasks:
        run.pin(task[3],task[4])
    worker=run.digest(Path(__file__))
    folder=ROOT/worker[:16]
    folder.mkdir(parents=True,exist_ok=True)
    locks=[(folder/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1=run.bind(gpu)
    _,_,_,q=c1.load_frozen_manifest_and_projs()
    ch=c1.make_channel_c1("tripwire_full_sscd_128")
    ms=c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES=g.TIMES
    banks=[g.bank(j,int(((g.RADIUS>=lo)&(g.RADIUS<hi)).sum())) for j,(lo,hi) in enumerate(g.BANDS)]
    rows,keys=[],{}
    for task,_ in tasks:
        _,meta,cond,path,png,r,cut,_,_=task
        uid=meta["uid"]
        if uid not in keys:
            c1.OUT_C1=path.parent
            kid=f"draft_four_{meta['slot']}"
            run.pin(c1.key_file_path(kid),meta["key"])
            keys[uid]=c1.load_existing_key(kid)
        key=keys[uid]
        with Image.open(path) as im:
            image=im.convert("RGB")
        ensure(sha256(image.tobytes()).hexdigest()==r["rgb"] and not r["pc"],"Pixels")
        feat=ms.encode_sscd([image])[0]
        states=p.trajectory(ms,[image])[0]
        v=core.verify_sample_blind(states[-1],key,ch,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":cut})
        ensure(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked" and
               abs(v["score_primary_raw"]-r["score"])<1e-6,"Verify")
        z=np.stack([core.latent_to_dct(t) for t in states])
        data,_=m.frame_data(z,g.split(core,ch,key,v),banks)
        ref=refs.pop(png)
        for kind in ("full","code"):
            ensure(np.allclose(data[kind],ref["features"][kind],atol=1e-9,rtol=0),"Readout")
        err=float(np.max(np.abs(np.subtract(data["code_random"],ref["random"]))))
        ensure(err<1e-8,"Control")
        rows.append(dict(uid=uid,condition=cond,png=png,code_delta=err,full_random=data["full_random"]))
        print(len(rows),uid,cond,flush=True)
    ensure(not refs,"Missing query")
    file=folder/"original.json"
    run.publish(file,dict(worker=worker,plan=PLAN,rows=rows))
    print("DONE",run.digest(file),flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
