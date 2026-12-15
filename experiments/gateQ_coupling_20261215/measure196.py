"""Compute query-level contractions and correlations, leaving image/latent data on 196."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import argparse
import os
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE.parent/"gateP_matched_20261215"
sys.path.insert(0,str(P))
import measure as m
from measure import O,N,J,G,n,o,field,g,c,h,ensure,verified

PP="7535d0425c092d91ae4a3933e6ff037aec9f9826af21fc5f0a8dec1ef321fcc2"
KINDS=("original","batch8","fp32")
PINS=dict(dev="e9bb3186de9d31bda15c76e72548f6d0ba537cbb4def94cce738e6c76364b06c",
          test="351f22d6d4ad6638ab31dbc732ad89ff4b234fea70920e621872924c1f4bface",
          transfer="b5eb58083f27de5c3a30951defa593fb8cddb831e3906b57e80c8d77969dd991")


def observations(z,parts):
    records=[]
    for lo,hi in g.BANDS:
        keep=(g.RADIUS>=lo)&(g.RADIUS<hi)
        zs=dict(zip(g.TIMES,z[:,keep],strict=True))
        b,_=g.history(np.stack([zs[t] for t in g.OLD]))
        b=np.vstack([b,g.residual(parts[1][keep],b)[0]])
        code=g.unit(parts[2][keep])
        ref,_=g.residual(parts[2][keep],b)
        new=np.stack([zs[t] for t in g.NEW])
        d,l,_=g.frame(new,b)
        a=g.unit(new)
        for _ in range(2):
            a-=(a@b.T)@b
        triangular=d@a.T
        ensure(np.max(np.abs(np.tril(triangular,-1)))<1e-11 and
               np.max(np.abs(np.diag(triangular)-l))<1e-11 and
               np.max(np.abs(d.T@triangular-a.T))<1e-11,"QR")
        records.append(dict(D=d,R=ref,C=code,T=triangular,q=int(keep.sum())-len(b)))
    return records


def compact(meas):
    bands=[]
    for b in range(2):
        matrices=[meas[k][b] for k in KINDS]
        q=matrices[0]["q"]
        ds=np.stack([t["D"] for t in matrices])
        rs=np.stack([t["R"] for t in matrices])
        cross=np.einsum("aki,bi->abk",ds,rs)*np.sqrt(q)
        bands.append(dict(q=q,T=[t["T"].tolist() for t in matrices],
                          reference=(rs@rs.T).tolist(),
                          angles=np.einsum("aki,bki->abk",ds,ds).tolist(),
                          cross=cross.tolist()))
    return bands


def pair_obs(obs,ids):
    result=[]
    for i,first in enumerate(obs):
        for j,second in enumerate(obs[:i]):
            dot=lambda name:[float(a[name]@b[name]) for a,b in zip(first,second)]
            r=dict(i=i,j=j,R=dot("R"),C=dot("C"))
            if ids[i]==ids[j]:
                r["D"]=[np.einsum("ij,ij->i",a["D"],b["D"]).tolist() for a,b in zip(first,second)]
            result.append(r)
    return result


def check_gpu(gpu):
    import schedule
    out=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid,memory.used,utilization.gpu",
                                 "--format=csv,noheader,nounits"],text=True).strip().split(", ")
    ensure(len(out)==3 and out[0]==schedule.ALL[gpu] and int(out[1])<256 and int(out[2])==0,"GPU not idle")
    procs=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-compute-apps=pid",
                                   "--format=csv,noheader,nounits"],text=True)
    ensure(not procs.strip(),"In use")


def main(plan,gpu):
    ensure(sys.platform=="linux" and HERE==Path("/data/liyanlei/watermark2_exp/gateQ_coupling_20261215"),"196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    for base,items in ((HERE,verified(HERE/"plan.json",plan)),(P,verified(P/"plan.json",PP)),
                       (O,verified(O/"plan.json",m.OPLAN)),(N,verified(N/"plan.json",o.NPIN)),
                       (J,verified(J/"plan.json",field.JP)["files"])):
        for name,pin in items.items():
            ensure(c.digest(base/name)==pin,name)
    import run
    run.inspect()
    import probe as p
    p.TIMES=g.TIMES
    panels={}
    for label,pin in PINS.items():
        rows=verified(P/PP[:16]/label/"matched.json",pin)["rows"]
        tasks=list(field.panel(label,p))
        ensure(len(tasks)==len(rows)==n.COUNTS[label],"Panel size")
        for (task,_),record in zip(tasks,rows,strict=True):
            run.pin(task[3],task[4])
            ensure(task[4]==record["png"] and record["plan"]==PP,"Archived trajectory")
        panels[label]=(tasks,rows)
        print("VERIFIED",label,len(rows),flush=True)
    if gpu is None:
        return
    root=HERE/plan[:16]
    root.mkdir(exist_ok=True)
    locks=[(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_gpu(gpu)
    core,c1=run.bind(gpu)
    _,_,_,Q=c1.load_frozen_manifest_and_projs()
    channel=c1.make_channel_c1("tripwire_full_sscd_128")
    ms=c1.ModelSuite(load_dinov2=False,load_lpips=False)
    emb=ms.encode_prompt_embeds(ms.pipe,[""],do_cfg=False)
    rules=h.replay.load("amplitude_fit")["folds"]["all"]["rules"]

    for group,(tasks,archived) in panels.items():
        dest=root/(group+".json")
        if dest.exists():
            cached=json.loads(dest.read_bytes())
            ensure(cached["plan"]==plan and cached["prior"]==PINS[group] and cached["group"]==group
                   and len(cached["rows"])==len(tasks),"Cached group")
            print("CACHED",group,run.digest(dest),flush=True)
            continue
        rows,obs,keys,tuples=[],[],{},{}
        for (task,record),prev in zip(tasks,archived,strict=True):
            _,meta,cond,path,png,r,cut,kp,_=task
            uid=meta["uid"]
            if uid not in keys:
                if kp is None:
                    c1.OUT_C1=path.parent
                    kid=f"draft_four_{meta['slot']}"
                    run.pin(c1.key_file_path(kid),meta["key"])
                    keys[uid]=c1.load_existing_key(kid)
                else:
                    keys[uid]=core.BlindGSPP.load(run.pin(kp,meta["key"]),use_fast_gf2=True)
            key=keys[uid]
            with Image.open(path) as im:
                image=im.convert("RGB")
            ensure(sha256(image.tobytes()).hexdigest()==r["rgb"] and not r["pc"],"Pixels")
            feat=ms.encode_sscd([image])[0]
            origin,trace=o.original(ms,p,image)
            vals={}
            score_delta=[]
            for name,states in [("original",origin),*m.alt_traces(ms,p,image,emb,trace)]:
                ensure(np.isfinite(states).all(),"Trajectory")
                decoded=core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
                    query_emb=feat,Q_proj=Q,veto_before_ecc=False,thresholds_primary={"cut":cut})
                ensure(not decoded["invalid_input"] and decoded["verdicts_primary"]["cut"]=="Watermarked","Baseline")
                score_delta.append(abs(decoded["score_primary_raw"]-r["score"]))
                tup=o.same_tuple(decoded)
                if name=="original":
                    tuples.setdefault(uid,tup)
                    parts=g.split(core,channel,key,decoded)
                ensure(tuples[uid]==tup,"Blind tuple")
                z=np.stack([core.latent_to_dct(t) for t in states])
                profile=p.profile(z[[g.TIMES.index(t) for t in g.OLD]],parts[0])
                early,amp,late=h.replay.margins(profile,rules)
                ensure(record["gate_h"]==h.late.accepts(True,early,amp,late),"H change")
                vals[name]=observations(z,parts)
                read=np.concatenate([np.sqrt(b["q"])*(b["D"]@b["R"]) for b in vals[name]])
                lengths=np.concatenate([np.diag(b["T"]) for b in vals[name]])
                ensure(np.max(np.abs(read-prev[name]["code"]))<1e-7 and
                       np.max(np.abs(lengths-prev[name]["code_lengths"]))<1e-9,"Reproduction")
            ensure(max(score_delta)<1.e-6,"Semantic")
            rows.append(dict(uid=uid,condition=cond,png=png,same=True,H=record["gate_h"],
                             score_delta=score_delta,bands=compact(vals)))
            obs.append(vals["original"])
            print(group,len(rows),uid,cond,flush=True)
        doc=dict(group=group,prior=PINS[group],plan=plan,rows=rows,
                 pairs=pair_obs(obs,[r["uid"] for r in rows]))
        run.publish(dest,doc)
        print("DONE",group,run.digest(dest),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("--gpu",type=int,choices=range(4))
    args=parser.parse_args()
    main(args.plan,args.gpu)
