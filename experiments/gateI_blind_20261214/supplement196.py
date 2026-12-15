"""Post hoc paired controls on the original archived sources."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import collect196 as c
from collect196 import HERE, H, G, BASE, digest, check, geo
from analysis import PLAN, verified

ORIGINAL = "fea525d5ac88877720afe846259ae14d38e7018444049c3dde555b57706b272b"


def lengths(z):
    result = []
    for lo,hi in geo.BANDS:
        use = (geo.RADIUS>=lo)&(geo.RADIUS<hi)
        path = dict(zip(geo.TIMES,z[:,use]))
        basis,_ = geo.history(np.array([path[t] for t in geo.OLD]))
        result.append(float(geo.residual(path[37],basis)[1]))
    return result


def control(z, templates, banks):
    full, mid, code = templates
    actual, random = [], []
    for j,(lo,hi) in enumerate(geo.BANDS):
        use = (geo.RADIUS>=lo)&(geo.RADIUS<hi)
        path = dict(zip(geo.TIMES,z[:,use]))
        basis,_ = geo.history(np.array([path[t] for t in geo.OLD]))
        bm = np.vstack([basis, geo.residual(mid[use],basis)[0]])
        # Independent reconstruction using full minus the projected midpoint direction.
        ref, _ = geo.residual(code[use],bm)
        full_ref, _ = geo.residual(full[use],bm)
        check(np.linalg.norm(ref-full_ref)<1e-6, "Conditional reference")
        scale = np.sqrt(int(use.sum())-len(bm))
        d,_,_ = geo.frame(np.array([path[t] for t in geo.NEW]),bm)
        actual.extend((scale*(d @ ref)).tolist())
        random.append(scale*geo.controls(banks[j],bm,ref))
    return np.array(actual), np.hstack(random).round(10).tolist()


def main(gpu):
    if sys.platform!="linux" or HERE!=BASE/"gateI_blind_20261214" or gpu not in range(4):
        raise RuntimeError("196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    for name, pin in verified(HERE/"plan.json",PLAN)["files"].items():
        check(digest(HERE/name)==pin, name)
    check(digest(H/"screen196.py")==c.H_WORKER,"Prior")
    check(digest(G/"run.py")=="79501ef137c1395575aed3d25c301acc223b8a65ecd0d4fb5de94e74f1412ca7","Loader")
    sys.path[:0] = [str(H),str(G)]
    import run
    import screen196 as h
    run.inspect()
    import probe as p
    run.pin(Path(p.__file__),"0185722e0c9deb834f1cfc0645d02dcfabf29007512543f005cc5783c9b9e73f")
    run.pin(Path(p.__file__).with_name("schedule.py"),
            "f1290a1d349dbacad2583714824847f910a0efebb42f9ba28644d8bf423811ab")
    prior = verified(H/"screen"/c.H_WORKER[:16]/"screen_result.json",c.H_RESULT)
    todo = list(c.panel(h,p,prior))
    rows = verified(HERE/PLAN[:16]/"measurements.json",ORIGINAL)["rows"]
    check(len(rows)==len(todo)==56,"Coverage")
    for name, m, cut, data in h.sources():
        root = G/name/m["code"][:16]/str(m["slot"])
        for cond,v in data.items():
            if not v["row"]["raw"]["accept"]:
                todo.append(("geometry",m,cond,root/("full_"+cond+".png"),v["png"],v["row"],cut,None,None))
    check(len(todo)==74 and len({item[4] for item in todo})==74,"Supplement")
    for t in todo:
        run.pin(t[3],t[4])
    worker = digest(Path(__file__))
    folder = HERE/worker[:16]
    folder.mkdir(exist_ok=True)
    lock = (folder/"worker.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    glock = (G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")
    fcntl.flock(glock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    channel = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    p.TIMES = geo.TIMES
    banks = [geo.bank(j,int(((geo.RADIUS>=lo)&(geo.RADIUS<hi)).sum()))
             for j,(lo,hi) in enumerate(geo.BANDS)]
    output, keys = [], {}
    for i,(phase,m,cond,path,png,r,cut,kp,_) in enumerate(todo):
        uid = m["uid"]
        dest = folder/f"{uid}_{cond}.json"
        if dest.exists():
            row = json.loads(dest.read_bytes())
            check((row["uid"],row["condition"],row["png"])==(uid,cond,png),"Identity")
            output.append(row)
            continue
        with Image.open(path) as im:
            image = im.convert("RGB")
        check(c.sha256(image.tobytes()).hexdigest()==r["rgb"],"RGB")
        states = p.trajectory(ms,[image])[0]
        z = np.stack([core.latent_to_dct(s) for s in states])
        row = dict(uid=uid,condition=cond,png=png,geometry=lengths(z))
        if phase!="geometry":
            if uid not in keys:
                if kp is None:
                    c1.OUT_C1 = path.parent
                    kid = f"draft_four_{m['slot']}"
                    run.pin(c1.key_file_path(kid),m["key"])
                    keys[uid] = c1.load_existing_key(kid)
                else:
                    keys[uid] = core.BlindGSPP.load(run.pin(kp,m["key"]),use_fast_gf2=True)
            key = keys[uid]
            feat = ms.encode_sscd([image])[0]
            v = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,
                  hash_mode="sscd",query_emb=feat,Q_proj=q,veto_before_ecc=False,
                  thresholds_primary={"cut":cut})
            check(v["verdicts_primary"]["cut"]=="Watermarked" and
                  abs(v["score_primary_raw"]-r["score"])<1e-6,"Baseline")
            y, random = control(z,geo.split(core,channel,key,v),banks)
            orig = rows[i]
            check(orig["png"]==png,"Order")
            delta = np.max(np.abs(y-orig["features"]["code"]))
            geo_delta = np.max(np.abs(np.array(row["geometry"])-np.array(orig["features"]["geometry"])[[0,4]]))
            check(delta<1e-7 and geo_delta<1e-9,"Reproduction")
            row.update(delta=float(delta),geo_delta=float(geo_delta),random=random)
        output.append(row)
        run.publish(dest,row)
        print(i+1,uid,cond,flush=True)
    run.publish(folder/"controls.json",dict(worker=worker,source=ORIGINAL,gpu=gpu,
                protocol=digest(HERE/"supplement.md"),rows=output))
    print("DONE",digest(folder/"controls.json"),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu",type=int,choices=range(4),required=True)
    main(cli.parse_args().gpu)
