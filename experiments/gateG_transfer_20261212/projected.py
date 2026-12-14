"""Single-step semantic re-embedding with and without a low-frequency constraint."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

import confirm
import rebind
import run
from freeze import HERE, check, digest, load, pin

RADIUS = 40
REBINDSHA = "e30eba808311adf1723cc47821735870850dd0ba67524a5161b23cf160efe736"


def variants(old, new, radii):
    """Same target message, and exactly matched DCT update energy for two controls."""
    old, new, radii = (np.asarray(x,dtype=np.float64) for x in (old,new,radii))
    check(old.shape == new.shape == radii.shape and np.isfinite([old,new,radii]).all(), "Bad inputs")
    delta = new-old
    constrained = np.where(radii >= RADIUS, delta, 0.)
    scale = np.linalg.norm(constrained)/max(1e-12,np.linalg.norm(delta))
    return dict(full=new, matched=old+scale*delta, projected=old+constrained)


def main(slot):
    import fcntl
    i = rebind.CASES[slot]
    bid = 6000+i
    plan, th, pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT / f"worker-{slot}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot, uuid), "GPU busy")
    pin(HERE/"rebind.py", REBINDSHA)
    ref = load(HERE/"diagnostic.json",rebind.DIAG)["rows"][slot]
    root = confirm.ROOT/"confirm"/str(i)
    doc = load(root/"result.json",ref["source_sha"])
    meta = doc["identity"]
    source = plan["cohorts"]["confirm"][i]
    check(meta["bid"] == bid and meta["uid"] == source["uid"] and meta["plan"] == run.PLAN, "Source")
    out = HERE/"projected4"/digest(Path(__file__))[:16]/str(i)
    out.mkdir(exist_ok=True, parents=True)
    check(not (out/"result.json").exists(), "Completed")
    core,c1 = run.bind(slot)
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"], "PC drift")
    key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",meta["key_sha"]))
    channel = c1.make_channel_c1(run.ARM)
    block = root/f"confirm100/block_{bid}"
    arm = block/"arms"/run.ARM
    sw,sn,pay = key.encode_signs(0,np.random.default_rng(meta["release_seed"]))
    with np.load(block/"block_prep.npz") as data:
        check(np.array_equal(data["sw"][0],sw) and np.array_equal(data["pay"][0],pay), "Seed drift")
    with np.load(arm/"rel_features.npz") as data:
        truth = data["h_true"][0]
    with Image.open(pin(arm/"images/00.png",doc["release"]["clean"])) as im:
        original = im.convert("RGB")
    payload = ms.encode_dinov2_128([original])[0]
    check(int(np.count_nonzero(payload!=truth))==ref["query_errors"],"Original drift")
    def template(bits):
        return core.latent_to_dct(channel.embed(0,key.k_prng,sw,sn,bits)["z_wm"])
    old = template(truth)
    cutoff = plan["rule"]["readouts"]["two_state"]["source_min"]
    candidates = variants(old,template(payload),core.dct_radial_grid().reshape(-1))
    rows = {}
    for name,w in candidates.items():
        z = core.dct_to_latent(w).astype(np.float32)
        image = ms.generate_native([source["prompt"]],z[None],bs=1)[0]
        image.save(out/(name+".png"))
        a,b = ms.encode_sscd([original,image])
        query = ms.encode_dinov2_128([image])[0]
        _,score,valid = core.score_tripwire_weighted_llr(payload,query,pj)
        check(valid,"Invalid hash")
        r = run.evaluate(ms,core,c1,key,channel,image,pj,th,pc,plan["rule"],doc["rows"]["clean"]["pc_seed"])
        rows[name] = dict(png=digest(out/(name+".png")),delta_norm=float(np.linalg.norm(w-old)),
            sscd=float(a@b),query_errors=int(np.count_nonzero(query!=payload)),known_score=float(score),
            blind=rebind.decision(r,cutoff))
        print(i,name,rows[name],flush=True)
    run.publish(out/"result.json",dict(index=i,script=digest(Path(__file__)),source_sha=ref["source_sha"],
                radius=RADIUS,threshold=th,cutoff=cutoff,rows=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--slot",type=int,choices=range(4),required=True)
    main(parser.parse_args().slot)
