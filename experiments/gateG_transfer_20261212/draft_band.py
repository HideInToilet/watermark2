"""Blindly reconstruct the message-independent midpoint on missing frequencies."""
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

import draft_read as rd
from draft_read import d,p,a,run,check,digest,pin,load,HERE

READ = "b2252d072c28ed551a00c91ec7b9178a5a121f84f643d5c74f74ddb3d395c6d1"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_band"/CODE[:16]


def complete(obs,mid,radius):
    high = radius>=40
    check(obs.shape==mid.shape==high.shape==(16384,) and np.isfinite([obs,mid,radius]).all(),"Spectrum")
    h = mid[high]
    check(h@h>0,"Empty high band")
    scale = float(np.clip((obs[high]@h)/(h@h),0.3,3.))
    return rd.splice(mid*scale,obs,radius),scale


def decode(core,key,channel,y,res,feat,q):
    if not res["sign_detected"]:
        return None,None
    index,sigma = res["index_hat"],res["sigma_hat"]
    mag,_,perm,seed = core.keyed_mag_streams(index,key.k_prng,d=16384)
    slots = channel._select_slots(sigma,mag,perm,seed)
    check(not slots["fallback"] and slots["mode"]=="single" and
          channel.slot_signature(slots)==res["slot_sig_hat"],"Channel mismatch")
    idx = slots["active"]
    mid = mag.copy()
    mid[idx] = 0.5*(mag[idx]+core.quantile_flip(mag[idx],K=slots["K"]))
    obs,scale = complete(core.latent_to_dct(y),core.latent_to_dct(sigma*mid),core.dct_radial_grid())
    msg = channel.extract_and_decode(core.dct_to_latent(obs),index,sigma,key.k_prng)["h_dec"]
    if msg is None:
        return None,scale
    _,score,valid = core.score_sscd_sym_and_asym(msg,feat,q)
    check(valid,"Invalid decoded score")
    return (msg,float(score)),scale


def main(slot):
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin(HERE/"draft_read.py",READ)
    pin(HERE/"draft_lock.py",p.SOURCE)
    pin(HERE/"draft_pair.py",a.PAIR)
    prior = load(HERE/"draft_results8.json",rd.PRIOR)
    ident,_,core,_,ms,key,channel,q,*_ = d.initialize(slot,"diagnostic")
    for unit in prior["units"]:
        m = unit["id"]
        if m["slot"]!=slot:
            continue
        check(m["key"]==ident["key"],"Key drift")
        v = unit["variants"]["projected"]
        _,_,folder,_,_ = d.config(slot,m["group"])
        with np.load(pin(folder/"arms"/d.rp.ARM/"rel_features.npz",m["rel"])) as rel:
            truth = rel["h_true"][m["pos"]]
        for c in p.CONDS:
            path = (d.ROOT if c=="clean" else p.ROOT)/m["group"]/str(slot)
            name = f"{m['uid']}_{c}.json"
            prev = json.loads((rd.ROOT/name).read_bytes())
            dest = ROOT/name
            identity = dict(parent=digest(rd.ROOT/name),code=CODE)
            if dest.exists():
                check(json.loads(dest.read_bytes())["identity"]==identity,"Resume")
                continue
            imfile = "projected.png" if c=="clean" else f"projected_{c}.png"
            with Image.open(pin(path/imfile,prev["identity"]["image"])) as src:
                im = src.convert("RGB")
            y = ms.invert_plain_ddim([im],bs=1)[0]
            feat = ms.encode_sscd([im])[0]
            res = core.verify_sample_blind(y,key,channel,is_dct_carrier=False,hash_mode="sscd",
                   query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"t94":d.ra.TH})
            check(not res["invalid_input"] and res["sign_detected"]==prev["sign"] and
                  res["ecc_decoded"]==prev["ecc"] and res["gs_raw_match"]==prev["raw"] and
                  (not prev["ecc"] or prev["score"]==res["score_primary_raw"]),"Blind replay")
            pred,gain = decode(core,key,channel,y,res,feat,q)
            errors = None if pred is None else int(np.sum(pred[0]!=truth))
            run.publish(dest,dict(identity=identity,gain=gain,errors=errors,
                                  score=None if pred is None else pred[1]))
            print("ROW",m["uid"],c,prev["ecc"],errors,flush=True)
    print("COMPLETE",slot,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
