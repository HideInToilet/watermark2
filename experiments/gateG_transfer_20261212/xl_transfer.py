"""Frozen SD2.1 readout on existing Gate E SDXL releases, one source per key."""
import argparse
from argparse import Namespace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from freeze import BASE, HERE, check, digest, load, pin
import two_state as ts

E = BASE/"gateE_sdxl_dct128"
ROOT = E/"runs/v2_1_recovery_20261212"
RUN = "ac240a3efa12205344d6d7b01457f48c2b283a3f457eaf0838b974ba1e56c450"
CAL = "bd6951c52753ae33accfa1c82783991c2eda8e63eb74855b7e65b40f2ac7482d"
QUEUE = "c8b7f52f29a1a9c3ab8cc539803b11bcfbe248e6af3e9c3fa93089ac85ff3d92"
LOCK = "68a77c98a429d954c5318276d86e1adae3cd7d338824632ae20f8f4069c5b442"
SUMMARY = "3574998ff6a2dfc84f488be2c59f47374e266527ef36da9e4898adc56df05f19"
MODULE = "886662d72eb8047e0956c7222d8980c90139f0999691c7bdff4c984b41d10fcf"
CASES = (133567,371552,534394,129135)
ARMS = ("sdxl_tripwire_appD","sdxl_dct_tail_128")
CONDS = ("clean","jpeg70","erasing25")


def features(x,y,k,side=128):
    """Scale radii by latent width. Return seven endpoint and seven partial cosines."""
    arr = np.asarray((x,y,k),dtype=np.float64)
    check(side in (64,128) and arr.shape==(3,4*side*side) and np.isfinite(arr).all(),"Bad latent")
    radius = np.tile(np.hypot(*np.indices((side,side))).ravel(),4)*(64/side)
    f = np.empty(14)
    for j,(a,b) in enumerate(zip(ts.BANDS,ts.BANDS[1:])):
        v = arr[:,(radius>=a)&(radius<b)]
        lengths = np.linalg.norm(v,axis=1)
        check(np.min(lengths)>1e-12,"Empty band")
        u,e,t = v/lengths[:,None]
        p,q,r = u@t,u@e,e@t
        f[j] = r
        f[j+7] = (p-q*r)/np.sqrt(max(1e-12,(1-q*q)*(1-r*r)))
    return f.round(8)


def readout(rt,im,arm,key,carrier):
    captured = []
    invert = rt.invert_latent
    def observe(z,**kwargs):
        captured.append(z.detach().clone())
        return invert(z,**kwargs)
    rt.invert_latent = observe
    try:
        y = rt.invert(im)
    finally:
        rt.invert_latent = invert
    check(len(captured)==1,"Inversion trace")
    stats,msg = carrier.candidate(arm,y,key)
    if msg is None:
        return stats,None
    decoded = key.decode_blind(carrier.coefficients(y,arm))
    check(decoded["detected"] and decoded["index_hat"]==stats["index_hat"],"Blind replay failed")
    k = carrier.embed(arm,decoded["sigma_hat"],key,decoded["index_hat"],msg)
    x = captured[0][0].float().cpu().numpy()
    return stats,features(*(carrier.coefficients(v,carrier.DCT) for v in (x,y,k)))


def inspect(slot):
    check(HERE==BASE/"gateG_transfer_20261212" and sys.platform=="linux","Only run on 196")
    pin(HERE/"two_state.py",MODULE)
    sys.path.insert(0,str(E))
    from tools.repo_policy.policy import COMPUTE_POLICY
    host = COMPUTE_POLICY.hosts["196"]
    os.environ.update(CUDA_VISIBLE_DEVICES=host.authorized_gpu_uuids[slot],HF_HOME=host.hf_home,
                      TOKENIZERS_PARALLELISM="false",**COMPUTE_POLICY.offline_env)
    from experiments.gateE_sdxl_dct128 import run as e
    e.assets.require_idle_gpu(host,slot)
    run = load(ROOT/"run.json",RUN)
    check(run["code"]==e.code_fingerprint() and run["queue_sha256"]==QUEUE and
          run["asset_lock_sha256"]==LOCK and run["dtype"]=="bf16","Unexpected Gate E lineage")
    summary = load(ROOT/"gateE_core_summary.json",SUMMARY)
    check(summary["status"]=="AUDIT_PASSED" and summary["calibration_sha256"]==CAL,"Core audit")
    queue = load(E/"inputs/queue.json",QUEUE)["cohorts"]["confirm32"]
    check(tuple(x["uid"] for x in queue[::8])==CASES,"Queue drift")
    cal = e.load_calibration(ROOT,CAL,RUN)
    entropy,available = e.entropy_file(ROOT,False)
    check(available==run["key_sha256"],"Keys changed")
    name = f"block_{slot}"
    key = e.carrier.make_key(name,entropy[name])
    return e,host,run,cal,key,name


def main(slot,dry):
    import fcntl
    lock = (HERE/ts.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    e,host,run,cal,key,name = inspect(slot)
    from experiments.gateE_sdxl_dct128 import runtime,panel
    uid = CASES[slot]
    script = digest(Path(__file__))
    work = HERE/"xl_probe"/script[:16]/str(slot)
    def inputs():
        for arm in ARMS:
            prefix = Path(name)/str(uid)/arm
            src = ROOT/"confirmation/inputs/jobs"/prefix/"release.png"
            with Image.open(src) as img:
                clean = img.convert("RGB")
            for c in CONDS:
                path = ROOT/"confirmation/confirm-core/jobs"/prefix/(c+".json")
                rec = e.read(path)
                ident = rec["identity"]
                check(ident["key_sha256"]==run["key_sha256"][name] and ident["release_sha256"]==digest(src)
                      and ident["calibration_sha256"]==CAL and ident["arm"]==arm and
                      e.config_sha256(rec["data"])==rec["data_sha256"],"Record drift")
                image = clean if c=="clean" else runtime.distort(clean,c,panel.seed_for(c,uid))
                observed = rec["data"]["outcome"]
                check(observed["image_sha256"]==sha256(panel.png_bytes(image)).hexdigest(),"RGB mismatch")
                yield arm,c,path,image,observed
    tasks = list(inputs())
    print("INPUTS",slot,uid,len(tasks),flush=True)
    if dry:
        return
    paths,variant,_,versions,upstream = e.static_preflight(Namespace(asset_lock=E/"inputs/asset_lock.json",
                                                                    asset_lock_sha=LOCK))
    check(versions==run["versions"] and upstream==run["upstream_sha256"],"Runtime drift")
    e.assets.require_idle_gpu(host,slot)
    rt = runtime.SDXLRuntime(paths,variant,run["dtype"],e.assets.UPSTREAM)
    import run as g
    for arm,c,path,image,obs in tasks:
        dest = work/f"{arm}_{c}.json"
        meta = dict(slot=slot,uid=uid,arm=arm,condition=c,source_sha=digest(path),script=script,
                    image=obs["image_sha256"],plan=ts.PLAN)
        if dest.exists():
            check(json.loads(dest.read_bytes())["identity"]==meta,"Checkpoint mismatch")
            continue
        base = panel.decision(arm,obs["stats"],cal)["accepted"]
        stats,f = readout(rt,image,arm,key,e.carrier)
        ref = obs["stats"]
        match = (stats["index_hat"]==ref["index_hat"] and (f is not None)==(ref["score"] is not None))
        score = None if f is None else float(f@ts.WEIGHTS)
        keep = bool(base and score is not None and score>=ts.CUTOFF)
        g.publish(dest,dict(identity=meta,base=base,keep=keep,score=score,match=match,
                  matches_delta=int(stats["raw_matches"]-ref["raw_matches"]),
                  profile=None if f is None else f.tolist()))
        print(arm,c,base,score,keep,match,flush=True)
    print("COMPLETE",slot,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--slot",type=int,choices=range(4),required=True)
    p.add_argument("--dry",action="store_true")
    args = p.parse_args()
    main(args.slot,args.dry)
