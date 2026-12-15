"""Conditional score-field derivatives with history-matched fixed controls."""
from pathlib import Path
from hashlib import sha256
import json
import os
import sys
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parent
G = ROOT.parent/"gateG_transfer_20261212"
H = ROOT.parent/"gateH_late_20261214"
I = ROOT.parent/"gateI_blind_20261214"
J = ROOT.parent/"gateJ_transfer_20261214"
sys.path[:0] = [str(I),str(H),str(G)]
import geometry as g
import collect196 as c
import screen196 as h
import analysis as a
from analysis import ensure, verified

JP = "3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe"
JPANEL = "3464c6ad67527ab4a43b57c24a032f560aea21a8e9fba0c0e342e190befb00f7"
JRESULT = "31e0fec65eb10a3068eced28d05eceba6f49ddd2fd9304a045dbf4ea112098dd"
SEED = 202612150


def bank():
    for j,(lo,hi) in enumerate(g.BANDS):
        use = (g.RADIUS>=lo)&(g.RADIUS<hi)
        rng = np.random.Generator(np.random.PCG64(SEED+j))
        yield use,g.unit(rng.standard_normal((512,int(use.sum()))))


def projected(path,full,mid,random):
    m = full.copy()
    info = []
    for use,raw in random:
        basis,ratio = g.history(np.vstack([path[:,use],mid[use]]))
        unit,frac = g.residual(full[use],basis)
        r = unit * (frac*np.linalg.norm(full[use]))
        m[use] -= r
        q = int(use.sum())-len(basis)
        null = g.residual(raw,basis)[0]
        directions = np.vstack([unit,null])
        error = float(np.abs(directions @ basis.T).max())
        ensure(error<1e-10,"Orthogonal complement")
        info.append((use,basis,r,directions,q,error,ratio))
    return m,info


def measurements(info,fields):
    z,work,size,diag = [],[],[],[]
    for use,b,r,d,q,err,ratio in info:
        pred,scale = g.residual(fields[:,use],b)
        z.append(-np.sqrt(q)*(d @ pred.T))
        work.extend((-fields[:,use] @ r).tolist())
        size.extend(scale.tolist())
        diag.append(dict(q=q,error=err,ratio=ratio))
    scores = np.hstack(z)
    ensure(np.isfinite(scores).all() and np.isfinite(work+size).all(),"Numerics")
    return dict(z=scores[0].tolist(),random=scores[1:].round(10).tolist(),work=work,size=size,diag=diag)


def grid(schedule):
    a2 = schedule.alphas_cumprod.detach().double().cpu().numpy()
    ensure(np.all((a2>0)&(a2<1)),"Noise schedule")
    log_s = .5*(np.log1p(-a2)-np.log(a2))
    out = []
    for target in (.5,1.,2.):
        t = int(np.argmin(np.abs(log_s-np.log(target))))
        out.append((t,float(np.sqrt(a2[t])),float(np.sqrt(1-a2[t]))))
    return out


def fields(ms,core,emb,x,m,steps,mode):
    import torch
    result = []
    noise = core.dct_to_latent(m)
    with torch.inference_mode():
        for t,alpha,sigma in steps:
            w = torch.as_tensor((alpha*x+sigma*noise)[None],device="cuda",dtype=torch.float16)
            stamp = torch.tensor(t,device="cuda",dtype=torch.long)
            inp = ms.inv_sched.scale_model_input(w,stamp)
            ensure(torch.equal(inp,w),"Unexpected scale")
            y = ms.pipe.unet(inp,stamp,encoder_hidden_states=emb,return_dict=False)[0].float()
            if mode=="v_prediction":
                y = alpha*y+sigma*w.float()
            else:
                ensure(mode=="epsilon","Unsupported prediction")
            result.append(core.latent_to_dct(y[0].cpu().numpy()))
    return np.stack(result)


def panel(group,p):
    old = verified(H/"screen"/c.H_WORKER[:16]/"screen_result.json",c.H_RESULT)
    if group!="transfer":
        hist = a.validate(verified(I/a.PLAN[:16]/"measurements.json","fea525d5ac88877720afe846259ae14d38e7018444049c3dde555b57706b272b"))
        for task,entry in zip(c.panel(h,p,old),hist,strict=True):
            ensure(task[4]==entry["png"],"Image order")
            if task[0]==group:
                yield task,entry
    else:
        src = J/JP[:16]
        history = {r["png"]:r for r in verified(src/"results.json",JRESULT)["rows"]}
        for batch in verified(src/"panel.json",JPANEL)["batches"]:
            for u in batch["units"]:
                m = u["id"]
                root = src/str(batch["group"])/str(m["slot"])
                for cond,item in u["arms"]["full"].items():
                    row = item["row"]
                    if row["raw"]["accept"]:
                        t = history[item["png"]]
                        rec = dict(rgb=row["rgb"],pc=row["pc"],score=row["raw"]["score"])
                        yield (group,m,cond,root/("full_"+cond+".png"),item["png"],rec,
                               .08438182195952518,None,None),dict(gate_h=t["H"])


def main(group,gpu):
    if sys.platform!="linux" or ROOT!=Path("/data/liyanlei/watermark2_exp/gateL_field_20261214"):
        raise RuntimeError("196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for name,digest in verified(J/"plan.json",JP)["files"].items():
        ensure(c.digest(J/name)==digest,name)
    import run
    run.inspect()
    import probe as p
    todo = list(panel(group,p))
    ensure(len(todo)==dict(dev=26,test=30,transfer=23)[group],"Size")
    for task,_ in todo:
        run.pin(task[3],task[4])
    worker = c.digest(Path(__file__))
    folder = ROOT/worker[:16]/group
    folder.mkdir(parents=True,exist_ok=True)
    locks = [(folder/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for lock in locks:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    channel = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    p.TIMES = g.TIMES
    import torch
    with torch.no_grad():
        emb = ms.encode_prompt_embeds(ms.pipe, [""], do_cfg=False)
    mode = ms.inv_sched.config.prediction_type
    steps = grid(ms.inv_sched)
    print(group,mode,steps,flush=True)
    random = list(bank())
    rows,keys = [],{}
    for task,entry in todo:
        _,m,cond,path,png,r,cut,kp,_ = task
        uid = m["uid"]
        dest = folder/f"{uid}_{cond}.json"
        if dest.exists():
            row = json.loads(dest.read_bytes())
            ensure(row["png"]==png,"Checkpoint")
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
        states = p.trajectory(ms,[image])[0]
        feat = ms.encode_sscd([image])[0]
        v = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":cut})
        ensure(v["verdicts_primary"]["cut"]=="Watermarked" and
               abs(v["score_primary_raw"]-r["score"])<1e-6,"Semantic")
        full,mid,_ = g.split(core,channel,key,v)
        path_z = np.stack([core.latent_to_dct(t) for t in states])
        row = dict(uid=uid,png=png,condition=cond,gate_h=entry["gate_h"])
        try:
            center,info = projected(path_z,full,mid,random)
            predictions = fields(ms,core,emb,states[0],center,steps,mode)
            row.update(measurements(info,predictions))
        except g.Degenerate as exc:
            row.update(unavailable=str(exc))
        run.publish(dest,row)
        rows.append(row)
        print(len(rows),uid,cond,flush=True)
    doc = dict(worker=worker,protocol=c.digest(ROOT/"protocol.md"),group=group,gpu=gpu,
               prediction=mode,grid=[list(t) for t in steps],rows=rows)
    run.publish(folder/"field.json",doc)
    print("DONE",c.digest(folder/"field.json"),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("group",choices=["dev","test","transfer"])
    cli.add_argument("--gpu",type=int,choices=range(4),required=True)
    args = cli.parse_args()
    main(args.group,args.gpu)
