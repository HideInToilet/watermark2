"""Numerical sensitivity of blind trajectory summaries on eight locked accepted queries."""
from pathlib import Path
from hashlib import sha256
import os,sys,argparse,json
import numpy as np
ROOT = Path(__file__).resolve().parent
N = ROOT.parent/"gateN_local_20261215"
sys.path.insert(0,str(N))
import collect as n
from collect import field,g,ensure,verified,lm,J,G
from field import h,a,c
NPIN = "c80bf17ac76d948db200008204ff56b51c716e69eb4a56aa9c08c6a6c593d5fd"
PICKS = {"test":((237511,"clean"),(237511,"reprompt_sd15"),(376358,"reprompt_sd15"),(477566,"blur3")),
         "transfer":((261596,"clean"),(261596,"reprompt_sd15"),(261596,"reprompt_sd21"),(95050,"blur3"))}
VARIANTS = ("original","batch8","open32","mixed","fp32","rounded")
CONTROL = {"test":"19648466e7d4054060f377096715690267882dad9376212f07eb21d0eae5ffac",
            "transfer":"0b1b2ae384fa567ac99407b45f30623a50913ccd8fcd72073ff877c13627e9be"}


def readouts(states,core,templates,banks,rules):
    freq = np.stack([core.latent_to_dct(t) for t in states])
    profile = banks["probe"].profile(freq[[g.TIMES.index(t) for t in g.OLD]],templates[0])
    e,r,l = h.replay.margins(profile,rules)
    values = dict(early=e,amplitude=r,late=l,H=h.late.accepts(True,e,r,l))
    frames,lengths = {},{}
    for name in ("full","code"):
        y,ds,ls = [],[],[]
        for lo,hi in g.BANDS:
            keep = (g.RADIUS>=lo)&(g.RADIUS<hi)
            path = dict(zip(g.TIMES,freq[:,keep]))
            b,_ = g.history(np.array([path[t] for t in g.OLD]))
            if name=="code":
                b = np.vstack([b,g.residual(templates[1][keep],b)[0]])
            v,_ = g.residual(templates[0 if name=="full" else 2][keep],b)
            d,scale,_ = g.frame(np.array([path[t] for t in g.NEW]),b)
            y.extend((np.sqrt(keep.sum()-len(b))*(d@v)).tolist())
            ds.append(d)
            ls.extend(scale.tolist())
        values[name]=y
        frames[name]=ds
        lengths[name]=ls
    spatial = np.stack([core.dct_to_latent(t).reshape(-1) for t in templates])
    vals,_,diag = lm.one(states.reshape(10,-1).astype(float),spatial,g,banks["raw"],False)
    values.update(native=vals[0].tolist(),random_ms=np.mean(vals[1:]**2,axis=1).tolist(),diag=diag,lengths=lengths)
    return values,frames


def original(ms,p,im):
    outputs = []
    step = ms.inv_sched.step
    def capture(out,t,lat,**kwargs):
        outputs.append((int(t),lat.detach().clone(),out.detach().clone()))
        return step(out,t,lat,**kwargs)
    ms.inv_sched.step = capture
    try:
        states = p.trajectory(ms,[im])[0]
    finally:
        ms.inv_sched.step = step
    ensure(len(outputs)==50 and all(a[1].dtype==outputs[0][1].dtype for a in outputs),"Updates")
    return states,outputs


def replay(ms,emb,trace,kind):
    import torch
    scheduler = ms.inv_sched
    scheduler.set_timesteps(50,device="cuda")
    z = trace[0][1].clone()
    dtype = torch.float32 if kind=="fp32" else torch.float16
    if kind!="copy":
        z = z.float()
    pe = emb.to(dtype=dtype)
    taps,drift,updates = [],[],[]
    with torch.inference_mode():
        for i,(t,(old_t,ref,pred)) in enumerate(zip(scheduler.timesteps,trace,strict=True)):
            ensure(int(t)==old_t,"Timesteps")
            if i in g.TIMES:
                taps.append(z[0].float().clone())
            drift.append(torch.linalg.vector_norm(z.float()-ref.float())/torch.linalg.vector_norm(ref.float()))
            if kind not in ("open32","copy"):
                inp = scheduler.scale_model_input(z,t).to(dtype=dtype)
                pred = ms.pipe.unet(inp,t,encoder_hidden_states=pe,return_dict=False)[0]
            new = scheduler.step(pred.to(dtype=z.dtype),t,z,return_dict=False)[0]
            updates.append(torch.linalg.vector_norm(new.float()-z.float()))
            z = new
        taps.append(z[0].float())
    return torch.stack(taps).cpu().numpy(),dict(max_start_error=float(torch.stack(drift).max()),
           sum_update_norms=float(torch.stack(updates).sum()),state_dtype=str(z.dtype))


def traces(ms,p,im,emb):
    import torch
    ref,trace = original(ms,p,im)
    copy,meta = replay(ms,emb,trace,"copy")
    ensure(np.array_equal(copy,ref) and meta["max_start_error"]==0,"Unchanged replay")
    yield "original",ref,meta
    yield "batch8",p.trajectory(ms,[im]*8)[0],{}
    for tag in ("open32","mixed"):
        z,log = replay(ms,emb,trace,tag)
        yield tag,z,log
    matmul,cudnn = torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        ms.pipe.unet.float()
        z,log = replay(ms,emb,trace,"fp32")
    finally:
        ms.pipe.unet.half()
        torch.backends.cuda.matmul.allow_tf32=matmul
        torch.backends.cudnn.allow_tf32=cudnn
    yield "fp32",z,log
    yield "rounded",z.astype(np.float16).astype(np.float32),{}


def same_tuple(v):
    return (v["index_hat"],v["sigma_hat"].tobytes(),v["h_dec"].tobytes())


def main(group,pin,gpu):
    ensure(sys.platform=="linux" and ROOT==Path("/data/liyanlei/watermark2_exp/gateO_precision_20261215"),"196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    for base,items in ((ROOT,verified(ROOT/"plan.json",pin)),(N,verified(N/"plan.json",NPIN)),
                       (J,verified(J/"plan.json",field.JP)["files"])):
        for k,v in items.items():
            ensure(c.digest(base/k)==v,k)
    import run
    run.inspect()
    import probe as p
    tasks = [t for t,y in field.panel(group,p) if (t[1]["uid"],t[2]) in PICKS[group]]
    prior = {r["png"]:r for r in verified(N/NPIN[:16]/group/"local.json",CONTROL[group])["rows"]}
    ensure(len(tasks)==4,"Missing")
    for task in tasks:
        run.pin(task[3],task[4])
    if gpu is None:
        print(group,len(tasks))
        return
    out = ROOT/pin[:16]/group
    out.mkdir(parents=True,exist_ok=True)
    locks = [(out/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    ch = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = g.TIMES
    banks = dict(probe=p,raw=lm.bank(16384,n.SEED+2))
    rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    emb = ms.encode_prompt_embeds(ms.pipe,[""],do_cfg=False)
    rows = []
    for _,m,cond,path,png,r,cut,kp,_ in tasks:
        uid = m["uid"]
        dest = out/f"{uid}_{cond}.json"
        if dest.exists():
            row = json.loads(dest.read_bytes())
            ensure(row["png"]==png and row["plan"]==pin,"Checkpoint")
            rows.append(row)
            continue
        c1.OUT_C1 = path.parent
        kid = f"draft_four_{m['slot']}"
        run.pin(c1.key_file_path(kid),m["key"])
        key = c1.load_existing_key(kid)
        with Image.open(path) as im:
            image = im.convert("RGB")
        ensure(sha256(image.tobytes()).hexdigest()==r["rgb"] and not r["pc"],"Pixels")
        feat = ms.encode_sscd([image])[0]
        variants = {}
        for tag,z,log in traces(ms,p,image,emb):
            ensure(np.isfinite(z).all(),"Nonfinite path")
            v = core.verify_sample_blind(z[-1],key,ch,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":cut})
            base = bool(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked")
            if tag=="original":
                ensure(base and abs(v["score_primary_raw"]-r["score"])<1e-6,"Baseline")
                tpl = g.split(core,ch,key,v)
                old = same_tuple(v)
                origin = z.astype(float)
            same = bool(base and same_tuple(v)==old)
            data,frame = readouts(z,core,tpl,banks,rules)
            if tag=="original":
                ensure(np.allclose(data["native"],prior[png]["z"][20:],atol=1e-6,rtol=0),"Reference")
                old_frame = frame
            angles,overlap = {},{}
            for keyname in ("full","code"):
                grams = np.array([x@y.T for x,y in zip(old_frame[keyname],frame[keyname])])
                angles[keyname] = np.diagonal(grams,axis1=1,axis2=2).reshape(-1).tolist()
                overlap[keyname] = (np.sum(grams**2,axis=(1,2))/4).tolist()
            rel = np.linalg.norm((z-origin).reshape(10,-1),axis=1)/np.linalg.norm(origin.reshape(10,-1),axis=1)
            data.update(base=base,same=same,relative=rel.tolist(),angles=angles,overlap=overlap,trace=log)
            variants[tag]=data
            print(uid,cond,tag,base,same,round(float(rel[-1]),7),round(np.mean(np.square(data["native"])),4),flush=True)
        ensure(tuple(variants)==VARIANTS,"Coverage")
        row = dict(plan=pin,uid=uid,condition=cond,png=png,variants=variants)
        run.publish(dest,row)
        rows.append(row)
    file = out/"precision.json"
    run.publish(file,dict(group=group,plan=pin,rows=rows))
    print("DONE",run.digest(file),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group",choices=tuple(PICKS))
    ap.add_argument("plan")
    ap.add_argument("--gpu",type=int,choices=range(4))
    args = ap.parse_args()
    main(args.group,args.plan,args.gpu)
