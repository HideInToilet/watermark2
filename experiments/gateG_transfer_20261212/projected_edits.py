"""Blind verification of the nine original Gate G edits on three new releases."""
import argparse
from pathlib import Path
from PIL import Image

import confirm
import rebind
import run
from freeze import HERE, check, digest, load, pin

AUDIT = "163e5f12d2838ba9128acf3abb99535ce37840fc3a6f2882bec982b680c93406"


def main(slot):
    import fcntl
    plan, th, pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT / f"worker-{slot}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot, uuid), "GPU busy")
    ref = load(HERE/"binding_audit.json",AUDIT)["projected"][slot]
    i = ref["index"]
    check(i == rebind.CASES[slot] and i!=0, "Case mismatch")
    root = confirm.ROOT/"confirm"/str(i)
    doc = load(root/"result.json",ref["source_sha"])
    bid = doc["identity"]["bid"]
    src = HERE/"projected4"/ref["script"][:16]/str(i)/"projected.png"
    png = ref["rows"]["projected"]["png"]
    with Image.open(pin(src,png)) as im:
        clean = im.convert("RGB")
    out = HERE/"projection_edits"/digest(Path(__file__))[:16]/f"{i}.json"
    check(not out.exists(),"Completed")
    core,c1 = run.bind(slot)
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC drift")
    key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",doc["identity"]["key_sha"]))
    channel = c1.make_channel_c1(run.ARM)
    cfg = plan["rule"]["readouts"]["two_state"]
    check(cfg["source_min"]==ref["cutoff"] and th==ref["threshold"],"Threshold drift")
    rows = {}
    for condition in panel.p.EDITS:
        orig = doc["rows"][condition]
        img = c1.apply_distortion(clean,condition,seed=700000+bid)
        r = run.evaluate(ms,core,c1,key,channel,img,pj,th,pc,plan["rule"],orig["pc_seed"])
        rows[condition] = dict(before=rebind.decision(orig,cfg["source_min"]),
            after=rebind.decision(r,cfg["source_min"]),rgb=panel.p.sha256(img.tobytes()).hexdigest(),
            pc_seed=orig["pc_seed"],drift=r["drift"])
        print(i,condition,rows[condition]["after"],flush=True)
    run.publish(out,dict(index=i,script=digest(Path(__file__)),audit=AUDIT,png=png,rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--slot",type=int,choices=(1,2,3),required=True)
    main(parser.parse_args().slot)
