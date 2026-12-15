"""Blind sparse DCT readout on archived, previously accepted images only."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import argparse
import os
import numpy as np

ROOT = Path(__file__).resolve().parent
G = ROOT.parent/"gateG_transfer_20261212"
H = ROOT.parent/"gateH_late_20261214"
I = ROOT.parent/"gateI_blind_20261214"
J = ROOT.parent/"gateJ_transfer_20261214"
sys.path[:0]=[str(I),str(H),str(G)]
import geometry as geo
import analysis as a
import screen196 as h
from analysis import ensure

TH = 0.2959440763523455
SELECT = (24,46,59,84,90,97)
SEED = 202612151


def archive(group):
    old = h.replay.load("amplitude_archive")
    ref_keys = set(old["keys"].values())
    test = [r for r in old["rows"] if r["arm"]=="dct" and r["i"] in SELECT and
            r["base"] and r["condition"] in h.CONDS and r["group"] in ("failures","paired")]
    ensure(len(test)==29 and len({t["i"] for t in test})==6,"Test count")
    dev,all_keys,all_ids = [],set(),set()
    for name,pin in h.ARCHIVES.items():
        doc = json.loads(h.checked(G/(name+".json"),pin))
        ensure(doc["cuts"]["dct"]==TH,"Calibration")
        for u in doc["units"]:
            m = u["id"]
            ensure(m["key"] not in ref_keys,"Key leakage")
            all_keys.add(m["key"])
            all_ids.add(m["uid"])
            for cond,item in u["arms"]["dct"].items():
                r = item["row"]
                if not r["raw"]["accept"]:
                    continue
                ensure(cond in h.CONDS[:4] and not r["pc"] and not r["veto"],"Calibration entry")
                dev.append(dict(uid=m["uid"],condition=cond,rgb=r["rgb"],png=item["png"],arm="dct",
                     score=r["raw"]["score"],root=G/name/m["code"][:16]/str(m["slot"]),
                     slot=m["slot"],key=m["key"]))
    ensure(len(all_keys)==len(all_ids)==8,"Development panel")
    ensure(len(dev)==22 and len({t["key"] for t in dev})==len({t["uid"] for t in dev})==7,"Development count")
    ensure(len({t["rgb"] for t in dev+test})==51 and len({t["uid"] for t in dev+test})==13,"Image overlap")
    if group=="dev":
        return dev
    for t in test:
        t["key"] = old["keys"][str(t["i"]//16)]
        ensure(t["before"] and not t["flag"],"Stored PC")
    ensure(len({t["key"] for t in test})==5,"Test keys")
    return test


def sparse(core,ch,key,v):
    idx,s,bits = v["index_hat"],v["sigma_hat"],v["h_dec"]
    g,mask,perm,seed = core.keyed_mag_streams(idx,key.k_prng,d=16384)
    slots = ch._select_slots(s,g,perm,seed)
    ensure(not slots["fallback"] and slots["K"]==1 and ch.kind=="dct_tail","Channel")
    act = slots["active"]
    ensure(len(act)==len(np.unique(act))==2048,"Support")
    pair = ch.embed(idx,key.k_prng,s,s,bits)
    flip = core.quantile_flip(g[act],K=1)
    mid = s*g
    mid[act] = s[act]*(g[act]+flip)/2
    code = s[act]*(1.-2.*(pair["cw"]^mask[act]))*(g[act]-flip)/2
    comp = mid.copy()
    comp[act] += code
    real = core.latent_to_dct(pair["z_wm"])
    error = float(np.abs(real-comp).max())
    ensure(error<1e-5,"Re-embedding")
    return act,mid[act],code,real,error


def read(z,act,mid,code,raw):
    path = dict(zip(geo.TIMES,z[:,act]))
    b,_ = geo.history(np.array([path[t] for t in geo.OLD]))
    b = np.vstack([b,geo.residual(mid,b)[0]])
    q = len(act)-len(b)
    d,scale,err = geo.frame(np.array([path[t] for t in geo.NEW]),b)
    r,norm = geo.residual(code,b)
    direct = geo.residual(mid+code,b)[0]
    ensure(np.linalg.norm(r-direct)<1e-8 and q==2041,"Projected support")
    bank = geo.unit(np.take(raw,act,axis=2))
    return dict(x=(np.sqrt(q)*(d @ r)).tolist(),q=q,smallest=float(min(norm,scale.min())),
                orth_error=err,random=(np.sqrt(q)*geo.controls(bank,b,r)).round(10).tolist())


def image_for(t,p):
    if "i" in t:
        b,pos = divmod(t["i"],16)
        folder,kp = p.location("D",b)
        p.pin(kp,t["key"])
        ensure(p.read(folder/"prep_meta.json")["rows"][pos]["source_uid"]==t["uid"],"Historical UID")
        (_,im,rgb), = p.inputs(None,folder,"D",t["condition"],[pos])
    else:
        from PIL import Image
        with Image.open(p.pin(t["root"]/("dct_"+t["condition"]+".png"),t["png"])) as src:
            im = src.convert("RGB")
        rgb = sha256(im.tobytes()).hexdigest()
        kp = None
    ensure(rgb==t["rgb"],"RGB")
    return im,kp


def worker(group,gpu,pin):
    if sys.platform!="linux" or ROOT!=Path("/data/liyanlei/watermark2_exp/gateM_slots_20261214"):
        raise RuntimeError("196 only")
    import fcntl
    os.umask(0o077)
    manifest = a.verified(ROOT/"plan.json",pin)
    for k,v in manifest.items():
        h.checked(ROOT/k,v)
    parent = a.verified(J/"plan.json","3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe")
    for k,v in parent["files"].items():
        h.checked(J/k,v)
    import run
    run.inspect()
    import probe as p
    ensure(run.load(run.D/"frozen/cal64_frozen_thresholds.json",run.CAL)["operating_points"]
           ["plain_ddim50"][p.ARM]["matched92"]["threshold"]==TH,"Gate D threshold")
    points = archive(group)
    imgs = [image_for(t,p) for t in points]
    print("Verified",group,len(points),flush=True)
    if gpu is None:
        return
    root = ROOT/pin[:16]/group
    root.mkdir(parents=True,exist_ok=True)
    locks = [(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    ch = c1.make_channel_c1(p.ARM)
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = geo.TIMES
    raw = np.random.Generator(np.random.PCG64(SEED)).standard_normal((512,4,16384))
    rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    keys,rows,identities = {},[],{}
    for t,(im,kp) in zip(points,imgs,strict=True):
        uid,c = t["uid"],t["condition"]
        if uid not in keys:
            if kp is not None:
                keys[uid] = core.BlindGSPP.load(kp,use_fast_gf2=True)
            else:
                c1.OUT_C1 = t["root"]
                kid = f"draft_four_{t['slot']}"
                run.pin(c1.key_file_path(kid),t["key"])
                keys[uid] = c1.load_existing_key(kid)
        key = keys[uid]
        feat = ms.encode_sscd([im])[0]
        for bs in ([1,8] if "i" in t else [1]):
            states = p.trajectory(ms,[im]*bs)[0]
            v = core.verify_sample_blind(states[-1],key,ch,is_dct_carrier=True,hash_mode="sscd",
                  query_emb=feat,Q_proj=q,veto_before_ecc=True,thresholds_primary={"cut":TH})
            eligible = not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked"
            if not eligible and bs==1 and "i" in t:
                continue
            ensure(eligible,"Blind gate "+str((uid,c)))
            act,mid,code,real,err = sparse(core,ch,key,v)
            z = np.stack([core.latent_to_dct(y) for y in states])
            profile = p.profile(z[[geo.TIMES.index(k) for k in geo.OLD]],real)
            fresh = h.replay.margins(profile,rules)
            old = h.replay.margins(t.get("profile",profile),rules)
            delta = float(np.max(np.abs(np.subtract(old,fresh))))
            if delta<1e-6:
                break
        ensure(delta<1e-6,"Profile "+str((uid,c,delta)))
        score = float(v["score_primary_raw"])
        ensure(abs(score-t.get("score",score))<1e-6,"Score")
        gate = h.late.accepts(True,*old)
        ensure(gate==h.late.accepts(True,*fresh),"Decision mismatch")
        decoded = (v["index_hat"],v["sigma_hat"].tobytes(),v["h_dec"].tobytes())
        same = decoded==identities.setdefault(uid,decoded)
        try:
            data = read(z,act,mid,code,raw)
        except geo.Degenerate as exc:
            data = dict(unavailable=str(exc))
        row = dict(panel=group,uid=uid,condition=c,rgb=t["rgb"],bs=bs,same=same,H=gate,delta=delta,
                   early=old[0],amplitude=old[1],late=old[2],semantic=score,split_error=err,**data)
        run.publish(root/f"{uid}_{c}.json",row)
        rows.append(row)
        print(len(rows),uid,c,bs,delta,flush=True)
    path = root/"measurements.json"
    run.publish(path,dict(plan=pin,group=group,rows=rows))
    print("DONE",run.digest(path),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group",choices=("dev","test"))
    ap.add_argument("plan")
    ap.add_argument("--gpu",type=int,choices=range(4))
    args = ap.parse_args()
    worker(args.group,args.gpu,args.plan)
