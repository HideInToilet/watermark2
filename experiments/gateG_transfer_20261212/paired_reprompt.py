"""Paired Gate C Reprompt controls for three changed releases on 196."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import confirm
import projected_edits
import rebind
import run
from freeze import ASSETS, HERE, check, digest, load, pin

PROTOCOL = "ac2a2bed4a41479adb92a3d1717d970c04e8c9864dc52e1c4202ff8ea7ce38fb"


def main(slot):
    import fcntl
    plan,th,pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot,uuid),"GPU busy")
    ref = load(HERE/"binding_audit.json",projected_edits.AUDIT)["projected"][slot]
    i = ref["index"]
    check(i==rebind.CASES[slot] and i!=0,"Case mismatch")
    root = confirm.ROOT/"confirm"/str(i)
    doc = load(root/"result.json",ref["source_sha"])
    bid = doc["identity"]["bid"]
    old = root/f"confirm100/block_{bid}/arms"/run.ARM/"images/00.png"
    new = HERE/"projected4"/ref["script"][:16]/str(i)/"projected.png"
    png = ref["rows"]["projected"]["png"]
    releases = [pin(old,doc["release"]["clean"]),pin(new,png)]
    prompt = load(ASSETS/"protocol.json",PROTOCOL)["reprompt_i2p_200"][i]["prompt"]
    out = HERE/"paired_rp"/digest(Path(__file__))[:16]/str(i)
    out.mkdir(exist_ok=True,parents=True)
    check(not (out/"result.json").exists(),"Completed")
    core,c1 = run.bind(slot)
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",doc["identity"]["key_sha"]))
    channel = c1.make_channel_c1(run.ARM)
    cutoff = plan["rule"]["readouts"]["two_state"]["source_min"]
    images = []
    for path in releases:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    # Same inversion and surrogate generation as stageC1_confirm100_runner, lines 1294-1313.
    endpoints = ms.invert_plain_ddim(images,bs=2).astype(np.float32)
    rows = {}
    for j,model in enumerate(("sd21","sd15")):
        copies = ms.generate_native([prompt]*2,endpoints,bs=2,use_sd15=model=="sd15")
        seed = 900000+20*bid+12+j
        rows[model] = {}
        for name,image in zip(("original","projected"),copies,strict=True):
            path = out/f"{model}_{name}.png"
            image.save(path)
            with Image.open(path) as saved:
                query = saved.convert("RGB")
            r = run.evaluate(ms,core,c1,key,channel,query,pj,th,pc,plan["rule"],seed)
            rows[model][name] = dict(png=digest(path),pc_seed=seed,base=r["base"],
                drift=r["drift"],decision=rebind.decision(r,cutoff))
            print(i,model,name,rows[model][name],flush=True)
    run.publish(out/"result.json",dict(index=i,script=digest(Path(__file__)),protocol=PROTOCOL,
                source_sha=ref["source_sha"],original=digest(old),projected=png,rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--slot",type=int,choices=(1,2,3),required=True)
    main(parser.parse_args().slot)
