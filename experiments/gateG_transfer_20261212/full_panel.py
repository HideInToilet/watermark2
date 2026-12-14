"""Full-SSCD diagnostic at fixed positions with original Gate C Imprint and Reprompt files."""
import json
from pathlib import Path
import sys
import numpy as np

from freeze import HERE,BASE,check,pin,load,digest
import run
import reprompt_probe as rp
import reprompt_audit as ra

POSITIONS = (0,10)
CONDITIONS = (*rp.CONDITIONS,"sibling_imprint_s150","cross_imprint_s150")
CODE = digest(Path(__file__))
ROOT = HERE/"full_panel"/CODE[:16]


def inventory(i):
    import probe as p
    pin(HERE/"reprompt_probe.py",ra.CODE)
    pin(HERE/"reprompt_audit.py","a84716f8669b5f79bd9dabdc6f7c98b24eaf7e45e7f565df69269ec9df91fea6")
    pin(HERE/"run.py",rp.h.CODE)
    pin(HERE/"amplitude.py",ra.FIT["script"])
    check(i in range(4) and p.C==rp.h.C,"Block drift")
    ids = load(BASE/"gateC_assets/protocol/gateC_manifest_v1.json",rp.h.MANIFEST)["splits"]["confirm100_blocks"][i]["indices"]
    root = p.C/f"confirm100/block_{i}/arms"/rp.ARM
    key = p.location("C",i)[1]
    check(digest(key) not in ra.FIT["folds"][str(i)]["keys"],"Key overlap")
    meta = json.loads((root/"prep_meta.json").read_bytes())
    for pos in POSITIONS:
        src = meta["rows"][pos]
        clean = pin(root/f"images/{pos:02d}.png",src["png_sha256"])
        for j,c in enumerate(CONDITIONS):
            folder = root/("imprint_live" if c in CONDITIONS[-2:] else "eval_core")
            ledger = folder/(c+"__plain_ddim50.json")
            rec = json.loads(ledger.read_bytes())
            pr = rec["provenance"]
            check((rec["arm"],rec["block_id"],rec["condition"],rec["track"],pr["key_sha256"],
                   pr["manifest_sha256"],pr["cal_sha256"])==
                  (rp.ARM,i,c,"plain_ddim50",digest(key),rp.h.MANIFEST,rp.h.CAL),"Ledger mismatch")
            r, = [r for r in rec["rows"] if r["pos"]==pos]
            check(r["source_uid"]==ids[pos]==src["source_uid"] and
                  r["dataset"]==src["dataset"]==("COCO" if pos==0 else "SDP"),"Prompt mismatch")
            path = clean
            if c in CONDITIONS[-2:]:
                group = c.rsplit("_",1)[0]
                fid = json.loads((folder/group/"imprint_fidelity.json").read_bytes())
                q, = [t for t in fid["rows"] if t["pos"]==pos]
                check(q["source_uid"]==ids[pos] and fid["provenance"]["key_sha256"]==digest(key)
                      and fid["stratum"]==group,"Wrong attack")
                path = pin(folder/group/f"{pos:02d}_s150.png",q["sha256_s150"])
            elif c.startswith("reprompt"):
                path = folder/(c+"_imgs")/f"{pos:02d}.png"
            ident = dict(block=i,pos=pos,uid=ids[pos],dataset=r["dataset"],condition=c,key=digest(key),
                         sha=digest(path),clean_sha=digest(clean),ledger=digest(ledger),code=CODE,fit=rp.FIT,
                         archived=r["verdicts_primary"]["t94"]=="Watermarked",pc_seed=1600000+i*1000+pos*10+j,
                         edit_seed=70000+i*100+pos if c in CONDITIONS[1:4] else None)
            yield ident,path,key,ROOT/f"{i}_{pos}_{c}.json"


def worker(i,dry):
    import fcntl
    lock = (HERE/run.PLAN[:16]/f"worker-{i}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _,_,pc = run.inspect()
    tasks = list(inventory(i))
    print("READY",i,len(tasks),CODE,flush=True)
    if dry:
        return
    core,c1 = run.bind(i)
    import probe as p
    import stageC2_pgd_pc as c2
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    cal = load(p.C/"cal50_frozen_thresholds.json",rp.h.CAL)
    check(cal["arms"][rp.ARM]["plain_ddim50"]["primary_94"]["threshold"]==ra.TH,"Threshold")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    channel = c1.make_channel_c1(rp.ARM)
    key = core.BlindGSPP.load(tasks[0][2],use_fast_gf2=True)
    for m,path,_,dest in tasks:
        image,rgb = rp.pixels(c1,path,m)
        if dest.exists():
            old = json.loads(dest.read_bytes())
            check(old["identity"]==m and old["rgb"]==rgb,"Checkpoint drift")
            continue
        feat = ms.encode_sscd([image])[0]
        pur = ms.encode_sscd(c2.purify_batch_pc(ms,[image],base_seed=m["pc_seed"]))[0]
        drift = c2.pc_drift_sscd(feat,pur,q)
        states = p.trajectory(ms,[image])[0]
        result = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"t94":ra.TH})
        check(not result["invalid_input"] and np.isfinite(states).all(),"Invalid inversion")
        eligible = bool(result["sign_detected"] and result["eligible_for_accept"])
        profile = None
        if eligible:
            signs = result["sigma_hat"]
            ref = channel.embed(result["index_hat"],key.k_prng,signs,signs,result["h_dec"])["z_wm"]
            profile = p.profile(np.stack([core.latent_to_dct(z) for z in states]),core.latent_to_dct(ref))
        flag = bool(drift["cos_drift"]>pc["sscd_cos_drift_q99"] or drift["ham_bits"]>pc["sscd_q128_ham_q99"])
        pre = c2.verifier_t94(result)=="Watermarked"
        run.publish(dest,dict(identity=m,rgb=rgb,eligible=eligible,profile=profile,drift=drift,flag=flag,
                             score=float(result["score_primary_raw"]) if eligible else None,pre=pre,base=pre and not flag))
        print("DONE",m["pos"],m["condition"],flush=True)
    print("COMPLETE",i,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dry":
        for i in range(4):
            worker(i,True)
    else:
        worker(int(sys.argv[1]),False)
