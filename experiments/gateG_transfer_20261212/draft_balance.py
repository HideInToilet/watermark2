"""Check bandwise sign recovery without changing payload observations or semantic cutoffs."""
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
from PIL import Image

import draft_four as f
from draft_four import d,p,run,check,pin,digest,load,HERE

PRIOR = "7ef31afed3772f505a538ca490d2e7e3488f1664d05b7737c0640ef200311803"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_balance"/CODE[:16]
BANDS = (0,8,16,24,40,56,72,91)


def balance(y,r):
    check(y.shape==r.shape==(16384,) and np.isfinite([y,r]).all() and
          r.min()>=0 and r.max()<BANDS[-1],"Invalid spectrum")
    out = np.empty_like(y,dtype=float)
    rms = []
    for lo,hi in zip(BANDS,BANDS[1:]):
        mask = (r>=lo)&(r<hi)
        check(mask.any(),"Empty band")
        s = float(np.sqrt(np.mean(y[mask]**2)))
        check(s>1e-12,"Degenerate spectrum")
        out[mask] = y[mask]/s
        rms.append(s)
    return out,rms


def query(core,ms,key,ch,q,im,prev):
    import draft_band
    feat = ms.encode_sscd([im])[0]
    y = ms.invert_plain_ddim([im],bs=1)[0]
    w,rms = balance(core.latent_to_dct(y),core.dct_radial_grid())
    record = dict(rms=rms)
    for label,z in (("original",y),("balanced",core.dct_to_latent(w))):
        res = core.verify_sample_blind(z,key,ch,is_dct_carrier=False,hash_mode="sscd",query_emb=feat,
                                      Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":d.ra.TH})
        check(not res["invalid_input"],"Bad sign query")
        pred,gain = draft_band.decode(core,key,ch,y,res,feat,q)
        score = None if pred is None else pred[1]
        if label=="original":
            check(res["sign_detected"]==prev["sign"] and score==prev["band"]["score"] and
                  gain==prev["gain"],"Blind replay")
        record[label] = dict(sign=bool(res["sign_detected"]),raw=int(res["gs_raw_match"]),
                             score=score,gain=gain)
    return record


def main(slot):
    import fcntl
    f.config()
    prior = load(HERE/"draft_four.json",PRIOR)
    check(prior["worker"]==f.CODE,"Worker mismatch")
    unit = prior["units"][slot]
    root = f.ROOT/str(slot)
    run.inspect()
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest = ROOT/f"{slot}.json"
    check(not dest.exists(),"Completed")
    core,c1 = run.bind(slot)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    key = core.BlindGSPP.load(pin(root/f"keys/draft_four_{slot}.pkl",unit["id"]["key"]),use_fast_gf2=True)
    ch = c1.make_channel_c1(d.rp.ARM)
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    rows = {}
    for c in p.CONDS:
        origin = unit["arms"]["projected"][c]
        with Image.open(pin(root/f"projected_{c}.png",origin["png"])) as src:
            im = src.convert("RGB")
        check(sha256(im.tobytes()).hexdigest()==origin["row"]["rgb"],"Image changed")
        result = query(core,ms,key,ch,q,im,origin["row"])
        rows[c] = dict(parent=origin["sha"],**result)
        print("ROW",slot,c,result["original"]["score"],result["balanced"]["score"],flush=True)
    run.publish(dest,dict(code=CODE,prior=PRIOR,id=unit["id"],rows=rows))
    print("COMPLETE",slot,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
