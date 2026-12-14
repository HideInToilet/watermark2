"""Replay a fixed eight-source challenge from archived Full-SSCD images on 196."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
import amplitude as amp
from freeze import HERE, BASE, check, digest, load, pin
import heldout as h
import two_state as ts
import run

FIT = "76186619acc099e6bee6e4ef29370e03fe131a530accdddd649b8fa6757a0f4e"
ARM = "tripwire_full_sscd_128"
CASES = ((4,16),(4,17),(4,16),(4,16))
CONDITIONS = ("clean","jpeg25","blur3","erasing25","reprompt_sd21","reprompt_sd15")
CODE = digest(Path(__file__))
ROOT = HERE/"reprompt_probe"/CODE[:16]


def inventory(i):
    import probe as p
    check(i in range(4) and p.C==h.C,"Block")
    pin(HERE/"run.py",h.CODE)
    pin(HERE/"heldout.py","b4b078a54f18660666688686bc41e60a99cedb0362af2491e9be961d3be74976")
    config = load(HERE/"amplitude_fit.json",FIT)
    pin(HERE/"amplitude.py",config["script"])
    manifest = load(BASE/"gateC_assets/protocol/gateC_manifest_v1.json",h.MANIFEST)
    ids = manifest["splits"]["confirm100_blocks"][i]["indices"]
    key = p.location("C",i)[1]
    check(digest(key) not in config["folds"][str(i)]["keys"],"Training key")
    root = h.C/f"confirm100/block_{i}/arms"/ARM
    folder = root/"eval_core"
    meta = json.loads((root/"prep_meta.json").read_bytes())
    check((meta["arm"],meta["block_id"])==(ARM,i),"Metadata")
    docs = {}
    for c in CONDITIONS:
        path = folder/(c+"__plain_ddim50.json")
        rec = json.loads(path.read_bytes())
        pr = rec["provenance"]
        check((rec["condition"],rec["arm"],rec["block_id"],rec["track"],pr["manifest_sha256"],
               pr["cal_sha256"],pr["key_sha256"])==(c,ARM,i,"plain_ddim50",h.MANIFEST,h.CAL,digest(key)),
              "Gate C lineage")
        check([r["pos"] for r in rec["rows"]]==list(range(20)),"Missing position")
        docs[c] = rec["rows"],digest(path)
    def accepted(c,pos):
        return docs[c][0][pos]["verdicts_primary"]["t94"]=="Watermarked"
    selected = tuple(next(pos for pos in range(start,start+6) if any(accepted(c,pos)
                     for c in CONDITIONS[-2:])) for start in (4,14))
    check(selected==CASES[i],"First surviving reprompt changed")
    for pos in selected:
        src = meta["rows"][pos]
        clean = pin(root/"images"/f"{pos:02d}.png",src["png_sha256"])
        for j,c in enumerate(CONDITIONS):
            history = docs[c][0][pos]
            check(src["source_uid"]==history["source_uid"]==ids[pos] and
                  history["dataset"]==src["dataset"]==("COCO" if pos<10 else "SDP"),"Source mismatch")
            path = folder/(c+"_imgs")/f"{pos:02d}.png" if c.startswith("reprompt") else clean
            ident = dict(block=i,pos=pos,uid=ids[pos],dataset=src["dataset"],condition=c,
                         sha=digest(path),clean_sha=digest(clean),ledger=docs[c][1],archived=accepted(c,pos),
                         key=digest(key),code=CODE,fit=FIT,pc_seed=1600000+1000*i+pos*10+j,
                         edit_seed=70000+i*100+pos if c in CONDITIONS[1:4] else None)
            yield ident,path,key,ROOT/f"{i}_{pos}_{c}.json"


def pixels(c1,path,m):
    with Image.open(pin(path,m["sha"])) as im:
        image = im.convert("RGB")
    if m["edit_seed"] is not None:
        image = c1.apply_distortion(image,m["condition"],seed=m["edit_seed"])
    check(image.size==(512,512),"Resolution")
    return image,sha256(image.tobytes()).hexdigest()


def worker(i,dry):
    import fcntl
    lock = (HERE/ts.PLAN[:16]/f"worker-{i}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _,_,pc = run.inspect()
    import probe as p
    tasks = list(inventory(i))
    print("READY",i,len(tasks),CODE,flush=True)
    if dry:
        return
    core,c1 = run.bind(i)
    import stageC2_pgd_pc as c2
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    cal = load(h.C/"cal50_frozen_thresholds.json",h.CAL)
    th = cal["arms"][ARM]["plain_ddim50"]["primary_94"]["threshold"]
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    key = core.BlindGSPP.load(tasks[0][2],use_fast_gf2=True)
    channel = c1.make_channel_c1(ARM)
    for m,path,_,dest in tasks:
        image,rgb = pixels(c1,path,m)
        if dest.exists():
            prev = json.loads(dest.read_bytes())
            check(prev["identity"]==m and prev["rgb"]==rgb,"Checkpoint")
            continue
        feat = ms.encode_sscd([image])[0]
        pur = ms.encode_sscd(c2.purify_batch_pc(ms,[image],base_seed=m["pc_seed"]))[0]
        drift = c2.pc_drift_sscd(feat,pur,q)
        flag = bool(drift["cos_drift"]>pc["sscd_cos_drift_q99"] or drift["ham_bits"]>pc["sscd_q128_ham_q99"])
        states = p.trajectory(ms,[image])[0]
        result = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
                query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"t94":th})
        check(np.isfinite(states).all() and not result["invalid_input"],"Inversion")
        eligible = bool(result["sign_detected"] and result["eligible_for_accept"])
        before = result["verdicts_primary"]["t94"]=="Watermarked"
        profile = None
        if eligible:
            signs = result["sigma_hat"]
            ref = channel.embed(result["index_hat"],key.k_prng,signs,signs,result["h_dec"])["z_wm"]
            profile = p.profile(np.stack([core.latent_to_dct(z) for z in states]),core.latent_to_dct(ref))
        row = dict(identity=m,rgb=rgb,eligible=eligible,profile=profile,drift=drift,flag=flag,
                   score=float(result["score_primary_raw"]) if eligible else None,pre=before,base=before and not flag)
        run.publish(dest,row)
        print("DONE",m["pos"],m["condition"],flush=True)
    print("COMPLETE",i,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dry":
        for block in range(4):
            worker(block,True)
    else:
        worker(int(sys.argv[1]),False)
