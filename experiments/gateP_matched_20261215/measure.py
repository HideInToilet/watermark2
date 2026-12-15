"""Paired arithmetic replays on existing queries with fixed controls on 196."""
from pathlib import Path
from hashlib import sha256
import os,sys,json,argparse
import numpy as np

ROOT = Path(__file__).resolve().parent
O = ROOT.parent/"gateO_precision_20261215"
sys.path.insert(0,str(O))
import precision as o
from precision import g,n,h,c,a,J,G,N,field,verified,ensure
OPLAN = "3d4b2ece0b4a81175bf2587f9b304f7cec87877f07d697cff3a0762f415e4dd8"
OLD = dict(test="b68bb0d67dbbbc2ff4335f4628306c1089f20f91abb43e705c573ac77d1f51aa",
           transfer="7a2d070154f879100095d1844da5ef8a2a9096332d07f0e2019e81b117e949d4")


def frame_data(z,parts,banks,original=False):
    values,frames = {},{}
    for name in ("full","code"):
        y,ds,ls = [],[],[]
        for j,(lo,hi) in enumerate(g.BANDS):
            keep = (g.RADIUS>=lo)&(g.RADIUS<hi)
            path = dict(zip(g.TIMES,z[:,keep]))
            b,_ = g.history(np.stack([path[t] for t in g.OLD]))
            if name=="code":
                b = np.vstack([b,g.residual(parts[1][keep],b)[0]])
            v,_ = g.residual(parts[0 if name=="full" else 2][keep],b)
            d,scale,_ = g.frame(np.stack([path[t] for t in g.NEW]),b)
            x = (d@v)[None,:]
            if not original:
                x = np.vstack([x,g.controls(banks[j],b,v)])
            y.append(np.sqrt(int(keep.sum())-len(b))*x)
            ds.append(d)
            ls.extend(scale.tolist())
        matrix = np.hstack(y)
        values[name] = matrix[0].tolist()
        if not original:
            values[name+"_random"] = matrix[1:].round(10).tolist()
        values[name+"_lengths"] = ls
        frames[name]=ds
    return values,frames


def alt_traces(ms,p,image,emb,trace):
    import torch
    yield "batch8",p.trajectory(ms,[image]*8)[0]
    matmul,cudnn = torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        ms.pipe.unet.float()
        z,_ = o.replay(ms,emb,trace,"fp32")
    finally:
        ms.pipe.unet.half()
        torch.backends.cuda.matmul.allow_tf32=matmul
        torch.backends.cudnn.allow_tf32=cudnn
    yield "fp32",z


def main(group,plan,gpu):
    ensure(sys.platform=="linux" and ROOT==Path("/data/liyanlei/watermark2_exp/gateP_matched_20261215"),"196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    for base,items in ((ROOT,verified(ROOT/"plan.json",plan)),(O,verified(O/"plan.json",OPLAN)),
                       (N,verified(N/"plan.json",o.NPIN)),(J,verified(J/"plan.json",field.JP)["files"])):
        for k,v in items.items():
            ensure(c.digest(base/k)==v,k)
    import run
    run.inspect()
    import probe as p
    tasks = list(field.panel(group,p))
    ensure(len(tasks)==n.COUNTS[group],"Coverage")
    prior = {}
    if group in OLD:
        prior = {r["png"]:r["variants"] for r in verified(O/OPLAN[:16]/group/"precision.json",OLD[group])["rows"]}
    for task,rec in tasks:
        run.pin(task[3],task[4])
    print("VERIFIED",group,len(tasks),flush=True)
    if gpu is None:
        return
    root = ROOT/plan[:16]/group
    root.mkdir(parents=True,exist_ok=True)
    locks = [(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    ch = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = g.TIMES
    emb = ms.encode_prompt_embeds(ms.pipe,[""],do_cfg=False)
    rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    banks = [g.bank(j,int(((g.RADIUS>=lo)&(g.RADIUS<hi)).sum())) for j,(lo,hi) in enumerate(g.BANDS)]
    raw = n.lm.bank(16384,n.SEED+2)
    keys,rows = {},[]
    for task,rec in tasks:
        _,m,cond,path,png,r,cut,kp,_ = task
        uid = m["uid"]
        dest = root/f"{uid}_{cond}.json"
        if dest.exists():
            row = json.loads(dest.read_bytes())
            ensure(row["png"]==png and row["plan"]==plan,"Checkpoint")
            rows.append(row)
            continue
        if uid not in keys:
            if kp is None:
                c1.OUT_C1 = path.parent
                kid = f"draft_four_{m['slot']}"
                run.pin(c1.key_file_path(kid),m["key"])
                keys[uid] = c1.load_existing_key(kid)
            else:
                keys[uid] = core.BlindGSPP.load(run.pin(kp,m["key"]),use_fast_gf2=True)
        key = keys[uid]
        with Image.open(path) as im:
            image = im.convert("RGB")
        ensure(sha256(image.tobytes()).hexdigest()==r["rgb"] and not r["pc"],"Pixels")
        feat = ms.encode_sscd([image])[0]
        def verify(states):
            v = core.verify_sample_blind(states[-1],key,ch,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":cut})
            return v,bool(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked")
        origin,trace = o.original(ms,p,image)
        v,base = verify(origin)
        ensure(base and abs(v["score_primary_raw"]-r["score"])<1e-6,"Original baseline")
        parts = g.split(core,ch,key,v)
        native = np.stack([core.dct_to_latent(t).reshape(-1) for t in parts])
        freq = np.stack([core.latent_to_dct(t) for t in origin])
        orig,oldframes = frame_data(freq,parts,banks,True)
        row = dict(uid=uid,png=png,condition=cond,panel=group,H=rec["gate_h"],plan=plan,original=orig)
        for tag,states in alt_traces(ms,p,image,emb,trace):
            ensure(np.isfinite(states).all(),"Nonfinite")
            new,passed = verify(states)
            same = bool(passed and o.same_tuple(new)==o.same_tuple(v))
            z = np.stack([core.latent_to_dct(t) for t in states])
            profile = p.profile(z[[g.TIMES.index(t) for t in g.OLD]],parts[0])
            e,amp,l = h.replay.margins(profile,rules)
            values,frames = frame_data(z,parts,banks)
            gram = np.array([x@y.T for x,y in zip(oldframes["code"],frames["code"])])
            local,_,diag = n.lm.one(states.reshape(10,-1).astype(float),native,g,raw,False)
            values.update(same=same,base=passed,H=h.late.accepts(True,e,amp,l),amplitude=amp,early=e,late=l,
                  angles=np.diagonal(gram,axis1=1,axis2=2).tolist(),overlap=float(np.sum(gram**2)/8),
                  native=float(np.mean(local[0]**2)),random_ms=np.mean(local[1:]**2,axis=1).round(10).tolist(),
                  endpoint=float(np.linalg.norm(states[-1].astype(float)-origin[-1])/np.linalg.norm(origin[-1].astype(float))))
            if png in prior:
                prev = prior[png][tag]
                ensure(all(np.allclose(prev[k],values[k],atol=1e-6,rtol=0) for k in ("full","code"))
                       and np.allclose(local[0],prev["native"],atol=1e-6,rtol=0),"Numerical repeat")
            row[tag]=values
        run.publish(dest,row)
        rows.append(row)
        print(len(rows),uid,cond,row["batch8"]["same"],row["fp32"]["same"],flush=True)
    file = root/"matched.json"
    run.publish(file,dict(group=group,plan=plan,rows=rows))
    print("DONE",run.digest(file),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group",choices=n.GROUPS)
    ap.add_argument("plan")
    ap.add_argument("--gpu",type=int,choices=range(4))
    args = ap.parse_args()
    main(args.group,args.plan,args.gpu)
