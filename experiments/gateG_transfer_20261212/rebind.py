"""Bounded semantic re-embedding on four previously diagnosed releases on 196."""
import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image

import run
from freeze import HERE, check, digest, load, pin

DIAG = "8e4331490a01b61e60884bde718487f6077cb1c332a00ebb71633f1b2a42e844"
CASES = (0, 7, 17, 23)


def choose(original, payload, encode, generate, score, threshold):
    """Use the first self-consistent release. Preserve the original on failure."""
    image = original
    records = []
    for step in range(3):
        query = encode(image)
        value = float(score(payload, query))
        check(np.isfinite(value), "Nonfinite semantic score")
        records.append(dict(step=step, different=int(np.count_nonzero(payload != query)), score=value))
        if value >= threshold:
            return image, step, records
        if step < 2:
            payload = query.copy()
            image = generate(payload)
    return original, 0, records


def decision(row, cutoff):
    score = row["scores"].get("two_state")
    return dict(semantic=row["semantic"], pc_flag=row["pc_flag"], eligible=row["eligible"],
                geometry=score, accepted=bool(row["base"] and score is not None and score >= cutoff))


def main(slot):
    import fcntl
    import confirm
    i = CASES[slot]
    bid = 6000+i
    plan, th, pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT / f"worker-{slot}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot, uuid), "GPU busy")
    ref = load(HERE/"diagnostic.json", DIAG)["rows"][slot]
    check(ref["index"] == i, "Case mismatch")
    root = confirm.ROOT/"confirm"/str(i)
    doc = load(root/"result.json",ref["source_sha"])
    meta = doc["identity"]
    check(meta["bid"] == bid and meta["plan"] == run.PLAN, "Mismatched source")
    out = HERE/"rebind4"/digest(Path(__file__))[:16]/str(i)
    out.mkdir(exist_ok=True,parents=True)
    check(not (out/"result.json").exists(), "Completed")
    core, c1 = run.bind(slot)
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"], "PC drift")
    key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl", meta["key_sha"]))
    channel = c1.make_channel_c1(run.ARM)
    block = root/f"confirm100/block_{bid}"
    arm = block/"arms"/run.ARM
    sw,sn,pay = key.encode_signs(0,np.random.default_rng(meta["release_seed"]))
    with np.load(block/"block_prep.npz") as data:
        check(np.array_equal(data["sw"][0],sw) and np.array_equal(data["pay"][0],pay), "Seed mismatch")
    with np.load(arm/"rel_features.npz") as data:
        truth = data["h_true"][0]
    with Image.open(pin(arm/"images/00.png",doc["release"]["clean"])) as im:
        original = im.convert("RGB")
    source = plan["cohorts"]["confirm"][i]
    check(meta["uid"] == source["uid"], "Wrong prompt")
    def generate(payload):
        latent = channel.embed(0,key.k_prng,sw,sn,payload)["z_wm"]
        return ms.generate_native([source["prompt"]],latent[None],bs=1)[0]
    def score(payload,query):
        _,value,valid = core.score_tripwire_weighted_llr(payload,query,pj)
        check(valid,"Invalid score")
        return value
    start = time.monotonic()
    selected,step,path = choose(original, truth, lambda im: ms.encode_dinov2_128([im])[0],
                                generate,score,th)
    elapsed = time.monotonic()-start
    check(abs(path[0]["score"]-ref["original"])<1e-5, "Original score drift")
    selected.save(out/"selected.png")
    with Image.open(out/"selected.png") as im:
        selected = im.convert("RGB")
    a,b = ms.encode_sscd([original,selected])
    print(i, "selected",step,path,"SSCD",float(a@b),flush=True)
    cutoff = plan["rule"]["readouts"]["two_state"]["source_min"]
    rows = {}
    for condition in ("clean","erasing25"):
        prev = doc["rows"][condition]
        image = selected if condition=="clean" else c1.apply_distortion(selected,condition,seed=700000+bid)
        now = run.evaluate(ms,core,c1,key,channel,image,pj,th,pc,plan["rule"],prev["pc_seed"])
        rows[condition] = dict(before=decision(prev,cutoff),after=decision(now,cutoff))
    run.publish(out/"result.json",dict(index=i,script=digest(Path(__file__)),source_sha=ref["source_sha"],
        selected_png=digest(out/"selected.png"),threshold=th,cutoff=cutoff,selected_step=step,
        trajectory=path,selection_seconds=elapsed,sscd_cosine=float(a@b),rows=rows))
    print("COMPLETE",i,rows,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--slot",type=int,choices=range(4),required=True)
    main(parser.parse_args().slot)
