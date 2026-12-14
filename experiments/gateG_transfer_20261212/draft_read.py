"""Read the first-pass SSCD carrier using the actual spectral support of each component."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from PIL import Image

import draft_lock as d
import draft_pair as p
import draft_audit as a
from freeze import HERE,check,digest,pin,load
import run

PRIOR = "bb4c3100cb7172ef5bea43cf50c2a97004eac6e29f2b65d4aabbdf9cfda48292"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_read"/CODE[:16]


def splice(low,full,radius):
    low,full,radius = [np.asarray(v,float) for v in (low,full,radius)]
    check(low.shape==full.shape==radius.shape==(16384,) and np.isfinite([low,full,radius]).all(),
          "Invalid coefficient profile")
    return np.where(radius<40,low,full)


def blind(core,ms,key,channel,q,im,rules):
    import probe
    states = probe.trajectory(ms,[im])[0]
    feat = ms.encode_sscd([im])[0]
    y = states[-1]
    res = core.verify_sample_blind(y,key,channel,is_dct_carrier=False,hash_mode="sscd",
           query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"t94":d.ra.TH})
    check(np.isfinite(states).all() and not res["invalid_input"],"Inversion")
    record = dict(sign=bool(res["sign_detected"]),ecc=bool(res["ecc_decoded"]),raw=int(res["gs_raw_match"]),
                  standard=None,aligned=None,score=None,profile=None)
    if not res["sign_detected"] or not res["eligible_for_accept"]:
        return record
    signs = res["sigma_hat"]
    ref = channel.embed(res["index_hat"],key.k_prng,signs,signs,res["h_dec"])
    grid = core.dct_radial_grid()
    freq = np.stack([core.latent_to_dct(z) for z in states])
    draft,full = [core.latent_to_dct(ref[name]) for name in ("z_ref","z_wm")]
    combined = splice(draft,full,grid)
    old = probe.profile(freq,full)
    new = probe.profile(freq,combined)
    record.update(standard=d.amp.margins(old,rules)["two_state"],aligned=d.amp.margins(new,rules)["two_state"],
                  score=float(res["score_primary_raw"]),profile=new)
    return record


def main(slot):
    import fcntl
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin(HERE/"draft_lock.py",p.SOURCE)
    pin(HERE/"draft_pair.py",a.PAIR)
    prior = load(HERE/"draft_results8.json",PRIOR)
    ident,_,core,c1,ms,key,channel,q,_,_,_,_ = d.initialize(slot,"diagnostic")
    rules = d.ra.FIT["folds"][str(slot)]["rules"]
    for unit in prior["units"]:
        m = unit["id"]
        if m["slot"]!=slot:
            continue
        check(m["key"]==ident["key"],"Key drift")
        v = unit["variants"]["projected"]
        for c in p.CONDS:
            if c=="clean":
                path = d.ROOT/m["group"]/str(slot)/"projected.png"
                expected = v["png"]
            else:
                path = p.ROOT/m["group"]/str(slot)/("projected_"+c+".png")
                expected = v["evidence"][c]["png"]
            with Image.open(pin(path,expected)) as src:
                im = src.convert("RGB")
            ref = v["rows"][c]
            check(sha256(im.tobytes()).hexdigest()==ref["rgb"],"Query mismatch")
            dest = ROOT/f"{m['uid']}_{c}.json"
            identity = dict(code=CODE,slot=slot,uid=m["uid"],condition=c,image=expected,prior=PRIOR)
            if dest.exists():
                check(json.loads(dest.read_bytes())["identity"]==identity,"Resume")
                continue
            r = blind(core,ms,key,channel,q,im,rules)
            run.publish(dest,dict(identity=identity,**r))
            print("ROW",m["uid"],c,r["sign"],r["ecc"],r["standard"],r["aligned"],flush=True)
    print("COMPLETE",slot,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
