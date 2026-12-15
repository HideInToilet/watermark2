"""Historical evaluation. Keep original source and key clusters intact."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
G = ROOT.parent/"gateG_transfer_20261212"
H = ROOT.parent/"gateH_late_20261214"
I = ROOT.parent/"gateI_blind_20261214"
J = ROOT.parent/"gateJ_transfer_20261214"
sys.path[:0] = [str(I),str(H),str(G)]
import geometry as geo
import screen196 as h
import supplement196 as sup
import analysis as a
import sensitivity as s


def fold(study,x,block):
    keep = study.fit & (study.block!=block)
    normal = keep & ~study.f
    w = a.weights(study.ids,normal)
    wf = a.weights(study.ids,keep & study.f)
    mean = np.einsum("i,ijk->jk",w,x)
    rms = np.maximum(np.sqrt(np.einsum("i,ijk->jk",w,(x-mean)**2)),1e-8)
    z = (x-mean)/rms
    axis = np.einsum("i,ijk->jk",wf,z)
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    def energy(read):
        v = (read-mean)/rms
        return np.sum(v**2,axis=-1)-np.sum(v*axis,axis=-1)**2
    cut = energy(x[normal]).min(axis=0)
    return energy,cut


def training():
    directory = J/"training" if (J/"training").is_dir() else I
    raw = a.verified(directory/"measurements.json",s.RAW)
    control = a.verified(directory/"controls.json","616a9f5479dfc45b8b05875c88ac4369da29587cc81f4b0e991248aa1ff159de")
    study = a.Study(a.validate(raw))
    xs = np.concatenate((study.array("code"),np.asarray([r["random"] for r in control["rows"][:56]])),axis=1)
    return {b:fold(study,xs,b) for b in range(4)}


def plan(panel,mod):
    meta = h.replay.load(panel)["rows"]
    passed = {(t["identity"]["block"],t["identity"]["pos"],t["identity"]["condition"]):t
              for t in meta if t["base"] and t["identity"]["condition"] in h.CONDS}
    dev = h.replay.load("draft_results8")["units"]
    keys = {t["id"]["slot"]:t["id"]["key"] for t in dev}
    seen_rgb = {v["rgb"] for t in dev for v in t["variants"]["full"]["rows"].values()}
    for block in range(4):
        for m,path,kp,_ in mod.inventory(block):
            key = (block,m["pos"],m["condition"])
            if key not in passed:
                continue
            t = passed.pop(key)
            a.ensure(t["identity"]==m and m["key"]==keys[block] and not t["flag"],"Lineage")
            a.ensure(t["rgb"] not in seen_rgb, "Development image duplication")
            yield t,path,kp
    a.ensure(not passed,"Missing records")


def main(gpu,panel):
    if sys.platform!="linux" or ROOT!=Path("/data/liyanlei/watermark2_exp/gateK_archive_20261214"):
        raise RuntimeError("196 only")
    import fcntl
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    import run
    run.inspect()
    import probe as p
    import full_panel as fp
    import reprompt_probe as rp
    pins = a.verified(J/"plan.json","3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe")
    for name,val in pins["files"].items():
        run.pin(J/name,val)
    run.pin(G/"full_panel.py","93fb2e23ff10e0bc1ce2c30d0db6bc116a7555f073dde8989cf65f4ec32de516")
    run.pin(G/"reprompt_probe.py",fp.ra.CODE)
    todo = list(plan(panel,fp if panel=="full_panel" else rp))
    a.ensure(len(todo)==(26 if panel=="full_panel" else 29),"Coverage")
    print("VERIFIED",panel,len(todo),flush=True)
    cal = training()
    worker = sha256(Path(__file__).read_bytes()).hexdigest()
    root = ROOT/worker[:16]/panel
    root.mkdir(exist_ok=True,parents=True)
    if gpu is None:
        return
    locks = [(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    channel = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = geo.TIMES
    banks = [geo.bank(j,int(((geo.RADIUS>=lo)&(geo.RADIUS<hi)).sum())) for j,(lo,hi) in enumerate(geo.BANDS)]
    folds = h.replay.load("amplitude_fit")["folds"]
    keys,rows = {},[]
    for t,path,kp in todo:
        m = t["identity"]
        uid,b,c = m["uid"],m["block"],m["condition"]
        out = root/f"{uid}_{c}.json"
        if out.exists():
            row = json.loads(out.read_bytes())
            a.ensure(row["rgb"]==t["rgb"] and row["uid"]==uid and row["condition"]==c,"Checkpoint")
            rows.append(row)
            continue
        if b not in keys:
            keys[b] = core.BlindGSPP.load(run.pin(kp,m["key"]),use_fast_gf2=True)
        key = keys[b]
        image,rgb = rp.pixels(c1,path,m)
        a.ensure(rgb==t["rgb"],"Pixels")
        states = p.trajectory(ms,[image])[0]
        feat = ms.encode_sscd([image])[0]
        v = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":fp.ra.TH})
        a.ensure(v["verdicts_primary"]["cut"]=="Watermarked" and
                 abs(v["score_primary_raw"]-t["score"])<1e-6,"Gate G")
        k = geo.split(core,channel,key,v)
        z = np.stack([core.latent_to_dct(y) for y in states])
        e,d,l = h.replay.margins(t["profile"],folds[str(b)]["rules"])
        fresh = h.replay.margins(p.profile(z[[geo.TIMES.index(i) for i in geo.OLD]],k[0]),folds[str(b)]["rules"])
        a.ensure(np.allclose([e,d,l],fresh,rtol=0,atol=1e-6),"Gate H")
        gate = h.late.accepts(True,e,d,l)
        code,random = sup.control(z,k,banks)
        func,cut = cal[b]
        score = func(np.vstack([code,random]))
        a.ensure(np.isfinite(score).all(),"Invalid scores")
        row = dict(uid=uid,condition=c,block=b,rgb=rgb,early=e,amplitude=d,late=l,H=gate,code=code.tolist(),
                   V=float(score[0]),cut=float(cut[0]),V_only=bool(score[0]>=cut[0]),
                   stacked=bool(gate and score[0]>=cut[0]),control_pass=(score[1:]>=cut[1:]).tolist())
        run.publish(out,row)
        print(uid,c,flush=True)
        rows.append(row)
    doc = dict(panel=panel,worker=worker,protocol=run.digest(ROOT/"protocol.md"),rows=rows)
    target = root/"evaluation.json"
    run.publish(target,doc)
    print("COMPLETE",run.digest(target),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel",choices=("full_panel","reprompt_challenge"))
    cli.add_argument("--gpu",type=int,choices=range(4))
    args = cli.parse_args()
    main(args.gpu,args.panel)
