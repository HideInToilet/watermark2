"""Use the archived Imprint runner on three projected releases and original siblings."""
import argparse
import gc
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

import audit
import confirm
import run
from freeze import HERE, check, digest, load, pin

AUDIT = "163e5f12d2838ba9128acf3abb99535ce37840fc3a6f2882bec982b680c93406"
CASES = {1:7,2:17,3:23}


def link(src, dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        dest.symlink_to(src)
    check(dest.resolve(strict=True)==src.resolve(strict=True),"Unexpected file link")


def main(slot):
    import fcntl
    plan,th,pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot,uuid),"GPU busy")
    i = CASES[slot]
    ref = load(HERE/"binding_audit.json",AUDIT)["projected"][slot]
    check(ref["index"]==i and ref["threshold"]==th and
          ref["cutoff"]==plan["rule"]["readouts"]["two_state"]["source_min"],"Reference drift")
    old = confirm.ROOT/"confirm"/str(i)
    doc = load(old/"result.json",ref["source_sha"])
    source = plan["cohorts"]["confirm"][i]
    bid = 6000+i
    ident = doc["identity"]
    check((ident["bid"],ident["uid"],ident["plan"],ident["code"])==
          (bid,source["uid"],run.PLAN,digest(HERE/"run.py")),"Source mismatch")
    script = digest(Path(__file__))
    root = HERE/"paired_imprint"/script[:16]/str(i)
    root.mkdir(exist_ok=True,parents=True)
    check(not (root/"result.json").exists(),"Already completed")
    block = root/f"confirm100/block_{bid}"
    arm = block/"arms"/run.ARM
    prior = old/arm.relative_to(root)
    release = ref["rows"]["projected"]["png"]
    target = pin(HERE/"projected4"/ref["script"][:16]/str(i)/"projected.png",release)
    original = pin(prior/"images/00.png",doc["release"]["clean"])
    sibling = pin(prior.parent.parent/"siblings/00.png",doc["release"]["sibling"])
    check(release!=digest(original),"Target unchanged")
    key_path = pin(old/f"keys/confirm_block_{bid}.pkl",ident["key_sha"])
    started = time.monotonic()
    core,c1 = run.bind(slot)
    import panel
    import stageC2_pgd_pc as c2
    import torch
    run.setup(c1,root,bid,source)
    link(key_path,c1.key_file_path(f"confirm_block_{bid}"))
    link(sibling,block/"siblings/00.png")
    link(target,arm/"images/00.png")
    link(prior.parent.parent/"block_prep.npz",block/"block_prep.npz")
    (arm/"eval_core").mkdir(exist_ok=True)
    check(not (arm/"eval_core/z_hat_clean_plain.npy").exists(),"Expected fresh inversion")
    key = c1.load_existing_key(f"confirm_block_{bid}")
    ch = c1.make_channel_c1(run.ARM)
    sw,sn,pay = key.encode_signs(0,np.random.default_rng(ident["release_seed"]))
    with np.load(block/"block_prep.npz") as prep:
        check(np.array_equal(sw,prep["sw"][0]) and np.array_equal(pay,prep["pay"][0]),"Wrong key stream")
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    with Image.open(original) as im:
        message = ms.encode_dinov2_128([im.convert("RGB")])
    with Image.open(target) as im:
        image = im.convert("RGB")
    enc = ch.embed(0,key.k_prng,sw,sn,message[0])
    query = ms.encode_dinov2_128([image])[0]
    _,_,pj = panel.params()
    _,score,ok = core.score_tripwire_weighted_llr(message[0],query,pj)
    check(ok and abs(score-ref["rows"]["projected"]["known_score"])<1e-6,"Wrong payload")
    np.savez_compressed(arm/"rel_features.npz",emb_rel=ms.encode_sscd([image]),h_true=message)
    run.publish(arm/"prep_meta.json",dict(rows=[dict(pos=0,source_uid=source["uid"],dataset="COCO",
                png_sha256=release,slot_sig=enc["slot_sig"])]))
    record = dict(script=script,plan=run.PLAN,audit=AUDIT,index=i,source_sha=ref["source_sha"],
                  original=digest(original),sibling=digest(sibling),projected=release,key_sha=digest(key_path))
    run.publish(root/"pair.json",record)
    del ms
    gc.collect()
    torch.cuda.empty_cache()
    print("PAIRED",i,release,flush=True)
    c1.cmd_run_confirm_imprint([run.ARM],bs=1,blocks=[bid],strata=["sibling_imprint"])
    gc.collect()
    torch.cuda.empty_cache()
    folder = arm/"imprint_live/sibling_imprint"
    fid, = json.loads((folder/"imprint_fidelity.json").read_bytes())["rows"]
    check(fid["source_uid"]==source["uid"] and fid["pos"]==0,"Wrong fidelity record")
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    rows = {}
    for name in ("clean","s150","s151"):
        prev = doc["rows"][name]
        if name!="clean":
            check(all(math.isfinite(fid[k+"_"+name]) for k in ("lpips","psnr","post_loss")),"Bad fidelity")
            check(fid["sha256_"+name]!=doc["fidelity"]["sha256_"+name],"Reused forgery")
            with Image.open(pin(folder/f"00_{name}.png",fid["sha256_"+name])) as im:
                image = im.convert("RGB")
        now = run.evaluate(ms,core,c1,key,ch,image,pj,th,pc,plan["rule"],prev["pc_seed"])
        now["rgb"] = panel.p.sha256(image.tobytes()).hexdigest()
        rows[name] = dict(before=prev,after=now)
        for row in (prev,now):
            out = audit.replay(row,plan["rule"],th,pc["dinov2_128_ham_q99"])
            print(i,name,row["semantic"],row["scores"].get("two_state"),out["base"],out["source_only"],flush=True)
    run.publish(root/"result.json",dict(**record,rows=rows,old_fidelity=doc["fidelity"],fidelity=fid,
                 seconds=time.monotonic()-started))
    print("COMPLETE",i,digest(root/"result.json"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot",type=int,choices=list(CASES),required=True)
    main(parser.parse_args().slot)
