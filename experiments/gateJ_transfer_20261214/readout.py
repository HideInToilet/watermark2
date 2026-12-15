"""Blind measurements for baseline-positive Full-SSCD cases, never issuer truth."""
import sys
import argparse
import json
from pathlib import Path
import numpy as np
import fresh


def read(a, plan, gpu, group):
    import fcntl
    from PIL import Image
    import probe as p
    import geometry as geo
    import supplement196 as sup
    import screen196 as h
    from hashlib import sha256
    lock = (fresh.G/a.run.PLAN[:16]/f"worker-{gpu}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    with fresh.batch(a,plan,group) as f:
        unit = a.collect(gpu)
        root = f.ROOT/str(gpu)
        m = unit["id"]
        a.check(m==f.identity(gpu,f.config()["sources"][gpu],m["key"]),"Source assignment")
        core,c1 = a.run.bind(gpu)
        _,_,_,q = c1.load_frozen_manifest_and_projs()
        c1.OUT_C1 = root
        kid = f"draft_four_{gpu}"
        a.pin(c1.key_file_path(kid),m["key"])
        key = c1.load_existing_key(kid)
        channel = c1.make_channel_c1("tripwire_full_sscd_128")
        ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
        p.TIMES = geo.TIMES
        rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
        banks = [geo.bank(j,int(((geo.RADIUS>=lo)&(geo.RADIUS<hi)).sum()))
                 for j,(lo,hi) in enumerate(geo.BANDS)]
        rows = []
        for cond,item in unit["arms"]["full"].items():
            r = item["row"]
            row = dict(uid=m["uid"],condition=cond,png=item["png"],base=r["raw"]["accept"])
            rows.append(row)
            if not row["base"]:
                continue
            with Image.open(a.pin(root/("full_"+cond+".png"),item["png"])) as im:
                image = im.convert("RGB")
            a.check(sha256(image.tobytes()).hexdigest()==r["rgb"],"RGB")
            states = p.trajectory(ms,[image])[0]
            feat = ms.encode_sscd([image])[0]
            v = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,
                    hash_mode="sscd",query_emb=feat,Q_proj=q,veto_before_ecc=False,
                    thresholds_primary={"cut":f.CUT["full"]})
            a.check(v["verdicts_primary"]["cut"]=="Watermarked" and not r["pc"] and
                    abs(v["score_primary_raw"]-r["raw"]["score"])<1e-6,"Acceptance")
            k = geo.split(core,channel,key,v)
            z = np.stack([core.latent_to_dct(s) for s in states])
            profile = p.profile(z[[geo.TIMES.index(t) for t in geo.OLD]],k[0])
            e,b,l = h.replay.margins(profile,rules)
            row.update(early=e,amplitude=b,late=l,gate_h=h.late.accepts(True,e,b,l),
                       snr=float(v["snr_hat"]),semantic=float(v["score_primary_raw"]))
            try:
                measured = geo.measure(z,k,banks)
                actual,random = sup.control(z,k,banks)
                a.check(np.allclose(actual,measured["features"]["code"],rtol=0,atol=1e-10),"Code split")
                row.update(features=measured["features"],diagnostics=measured["diagnostics"],
                           random=random)
            except geo.Degenerate as exc:
                row.update(unavailable=str(exc))
        a.run.publish(root/"blind.json",dict(plan=plan,rows=rows,receipt=unit["receipt"]))
        print("READ",m["uid"],len(rows),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("gpu",type=int,choices=range(4))
    parser.add_argument("group",type=int,choices=range(2))
    args = parser.parse_args()
    read(fresh.verify(args.plan),args.plan,args.gpu,args.group)
