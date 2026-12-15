"""Re-read locked Full-SSCD images on 196 and keep local second-order summaries only."""
from pathlib import Path
from hashlib import sha256
import sys,os,argparse,json
import numpy as np
import local_moments as lm

ROOT = Path(__file__).resolve().parent
L = ROOT.parent/"gateL_field_20261214"
sys.path.insert(0,str(L))
import field
from field import c,g,J,G,verified,ensure

SEED = 202612152
GROUPS = ("dev","test","transfer")
COUNTS = dict(zip(GROUPS,(26,30,23)))


def features(core,z,parts,banks):
    dct = np.stack([core.latent_to_dct(s) for s in z])
    bands = []
    endpoint = []
    diag = []
    for j,(lo,hi) in enumerate(g.BANDS):
        use = (g.RADIUS>=lo)&(g.RADIUS<hi)
        x,e,d = lm.one(dct[:,use],np.asarray(parts)[:,use],g,banks[j],True)
        bands.append(x)
        endpoint.extend(e[0].tolist())
        diag.append(d)
    native = np.stack([core.dct_to_latent(t).reshape(-1) for t in parts])
    spatial,_,d = lm.one(z.reshape(len(z),-1).astype(float),native,g,banks[2],False)
    diag.append(d)
    all_forms = np.hstack([*bands,spatial])
    return dict(z=all_forms[0].tolist(),random=all_forms[1:].round(9).tolist(),endpoint=endpoint,diag=diag)


def main(group,plan,gpu):
    ensure(sys.platform=="linux" and ROOT==Path("/data/liyanlei/watermark2_exp/gateN_local_20261215"),"196 only")
    import fcntl
    from PIL import Image
    os.umask(0o077)
    for name,pin in verified(ROOT/"plan.json",plan).items():
        ensure(c.digest(ROOT/name)==pin,"Plan "+name)
    for name,pin in verified(J/"plan.json",field.JP)["files"].items():
        ensure(c.digest(J/name)==pin,"Baseline "+name)
    import run
    run.inspect()
    import probe as p
    todo = list(field.panel(group,p))
    ensure(len(todo)==COUNTS[group],"Coverage")
    for t,y in todo:
        run.pin(t[3],t[4])
    print("VERIFIED",group,len(todo),flush=True)
    if gpu is None:
        return
    root = ROOT/plan[:16]/group
    root.mkdir(parents=True,exist_ok=True)
    locks = [(root/"worker.lock").open("a"),(G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")]
    for f in locks:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    core,c1 = run.bind(gpu)
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    ch = c1.make_channel_c1("tripwire_full_sscd_128")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    p.TIMES = g.TIMES
    banks = [lm.bank(int(np.count_nonzero((g.RADIUS>=lo)&(g.RADIUS<hi))),SEED+j)
             for j,(lo,hi) in enumerate(g.BANDS)]+[lm.bank(16384,SEED+2)]
    rows,keys = [],{}
    for task,res in todo:
        _,m,cond,path,png,r,cut,kp,_ = task
        uid = m["uid"]
        dest = root/f"{uid}_{cond}.json"
        if dest.exists():
            row = json.loads(dest.read_bytes())
            ensure(row["png"]==png and row["plan"]==plan,"Checkpoint")
            rows.append(row)
            continue
        if uid not in keys:
            if kp is None:
                c1.OUT_C1 = path.parent
                kid = f"draft_four_{m['slot']}"
                run.pin(c1.key_file_path(kid),m["key"])
                keys[uid] = c1.load_existing_key(kid)
            else:
                keys[uid] = core.BlindGSPP.load(run.pin(kp,m["key"]),use_fast_gf2=True)
        key = keys[uid]
        with Image.open(path) as im:
            image = im.convert("RGB")
        ensure(sha256(image.tobytes()).hexdigest()==r["rgb"] and not r["pc"],"Pixels")
        z = p.trajectory(ms,[image])[0]
        feat = ms.encode_sscd([image])[0]
        v = core.verify_sample_blind(z[-1],key,ch,is_dct_carrier=False,hash_mode="sscd",
              query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"cut":cut})
        ensure(v["verdicts_primary"]["cut"]=="Watermarked" and abs(v["score_primary_raw"]-r["score"])<1e-6,"Gate")
        parts = g.split(core,ch,key,v)
        row = dict(uid=uid,png=png,condition=cond,H=res["gate_h"],plan=plan,panel=group)
        try:
            row.update(features(core,z,parts,banks))
        except g.Degenerate as exc:
            row.update(unavailable=str(exc))
        run.publish(dest,row)
        rows.append(row)
        print(len(rows),uid,cond,"z" in row,flush=True)
    result = root/"local.json"
    run.publish(result,dict(plan=plan,group=group,rows=rows))
    print("DONE",c.digest(result),flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("group",choices=GROUPS)
    ap.add_argument("plan")
    ap.add_argument("--gpu",type=int,choices=range(4))
    args = ap.parse_args()
    main(args.group,args.plan,args.gpu)
