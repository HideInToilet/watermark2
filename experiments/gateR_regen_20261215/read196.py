"""Archived utility at the same DCT blind operating point, only on 196."""
from pathlib import Path
import os,sys,argparse
import numpy as np
HERE=Path(__file__).resolve().parent
M=HERE.parent/"gateM_slots_20261214"
sys.path.insert(0,str(M))
import slots196 as s
from slots196 import h,geo,ensure,G,J,TH
from analysis import verified
from moments import PLAN


def selected():
    archive=h.replay.load("amplitude_archive")
    points={}
    for r in archive["rows"]:
        if r["arm"]!="dct" or not r["base"] or "imprint" in r["condition"]:
            continue
        k=(r["uid"],r["condition"])
        if k in points:
            ensure(r["rgb"]==points[k]["rgb"] and r["profile"]==points[k]["profile"],"Repeated image")
            continue
        ensure(r["before"] and not r["flag"],"Baseline PC")
        points[k]=dict(r,key=archive["keys"][str(r["i"]//16)])
    ensure(len(points)==108,"Historical images")
    targets=[t for t in points.values() if 0<=t["margins"]["path"]<=.003 or t["condition"]=="regen_s06"]
    ensure(len(targets)==17 and len({t["rgb"] for t in targets})==17,"Scope")
    return targets


def main(plan,gpu):
    ensure(sys.platform=="linux" and HERE==Path("/data/liyanlei/watermark2_exp/gateR_regen_20261215"),"196 only")
    import fcntl
    os.umask(0o077)
    import run
    run.inspect()
    import probe as p
    for folder,data in ((HERE,verified(HERE/"plan.json",plan)),(M,verified(M/"plan.json",PLAN)),
          (J,verified(J/"plan.json","3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe")["files"])):
        for file,pin in data.items():
            run.pin(folder/file,pin)
    ensure(run.load(run.D/"frozen/cal64_frozen_thresholds.json",run.CAL)["operating_points"]
       ["plain_ddim50"][p.ARM]["matched92"]["threshold"]==TH,"Threshold")
    tasks=selected()
    images=[s.image_for(t,p) for t in tasks]
    print("VERIFIED",len(tasks),flush=True)
    if gpu is None:
        return
    root=HERE/plan[:16]
    root.mkdir(exist_ok=True)
    locks=[(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1=run.bind(gpu)
    _,_,_,q=c1.load_frozen_manifest_and_projs()
    ch=c1.make_channel_c1(p.ARM)
    ms=c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES=geo.TIMES
    raw=np.random.Generator(np.random.PCG64(s.SEED)).standard_normal((512,4,16384))
    rules=h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    keys,rows,seen={},{},{}
    for t,(im,kp) in zip(tasks,images,strict=True):
        uid,cond=t["uid"],t["condition"]
        dest=root/f"{uid}_{cond}.json"
        if uid not in keys:
            keys[uid]=core.BlindGSPP.load(kp,use_fast_gf2=True)
        key=keys[uid]
        feat=ms.encode_sscd([im])[0]
        states=p.trajectory(ms,[im]*8)[0]
        v=core.verify_sample_blind(states[-1],key,ch,is_dct_carrier=True,hash_mode="sscd",
              query_emb=feat,Q_proj=q,veto_before_ecc=True,thresholds_primary={"cut":TH})
        ensure(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked","Baseline")
        act,mid,code,real,err=s.sparse(core,ch,key,v)
        z=np.stack([core.latent_to_dct(y) for y in states])
        profile=p.profile(z[[geo.TIMES.index(k) for k in geo.OLD]],real)
        fresh=h.replay.margins(profile,rules)
        old=h.replay.margins(t["profile"],rules)
        delta=float(np.max(np.abs(np.subtract(old,fresh))))
        ensure(delta<1e-6 and abs(t["margins"]["path"]-old[1])<1e-8,"Match")
        H=h.late.accepts(True,*old)
        ensure(H==h.late.accepts(True,*fresh),"Gate H")
        tup=(v["index_hat"],v["sigma_hat"].tobytes(),v["h_dec"].tobytes())
        same=tup==seen.setdefault(uid,tup)
        r=dict(uid=uid,condition=cond,rgb=t["rgb"],bs=8,same=same,H=H,delta=delta,
            early=old[0],amplitude=old[1],late=old[2],semantic=float(v["score_primary_raw"]),
            split_error=err,**s.read(z,act,mid,code,raw))
        run.publish(dest,r)
        rows[(uid,cond)]=r
        print(len(rows),uid,cond,delta,flush=True)
    dst=root/"regen.json"
    run.publish(dst,dict(plan=plan,rows=list(rows.values())))
    print("DONE",run.digest(dst),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--gpu",type=int,choices=range(4))
    args=ap.parse_args()
    main(args.plan,args.gpu)
