"""First-pass low-frequency retention for the spatial SSCD carrier on 196."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from PIL import Image

import amplitude as amp
import full_panel as fp
import reprompt_audit as ra
import reprompt_probe as rp
import projected
import run
from freeze import HERE,ASSETS,D,check,digest,load,pin

PANEL = "34e73e1ce4b3df9035779084551a6e9394f43508e609ccc8ca31cdaa5102f8b3"
PROTOCOL = "ac2a2bed4a41479adb92a3d1717d970c04e8c9864dc52e1c4202ff8ea7ce38fb"
ISSUER = "3ab9800326fa4253912ba3a7b7c051080cccfe18084126baa49cfdea177cc74d"
STRONG = 0.2959440763523455
GROUPS = {"diagnostic":(10,10,0,0),"remaining":(0,0,10,10)}
VARIANTS = ("full","matched","projected")
CODE = digest(Path(__file__))
ROOT = HERE/"draft_lock"/CODE[:16]


def config(slot,group):
    pin(HERE/"projected.py",ISSUER)
    pin(HERE/"full_panel.py","93fb2e23ff10e0bc1ce2c30d0db6bc116a7555f073dde8989cf65f4ec32de516")
    _,_,pc = run.inspect()
    import probe as p
    check(projection_threshold(p.ARM)==STRONG and projected.RADIUS==40,"Operating point")
    prior = load(HERE/"full_panel.json",PANEL)
    pos = GROUPS[group][slot]
    old, = [r for r in prior["rows"] if (r["identity"]["block"],r["identity"]["pos"],
            r["identity"]["condition"])==(slot,pos,"clean")]
    m = old["identity"]
    proto = load(ASSETS/"protocol.json",PROTOCOL)
    src = proto["sources"][m["uid"]]
    check(src["uid"]==m["uid"] and src["dataset"]==m["dataset"],"Wrong prompt")
    folder = rp.h.C/f"confirm100/block_{slot}"
    key = pin(p.location("C",slot)[1],m["key"])
    arm = folder/"arms"/rp.ARM
    pin(arm/f"images/{pos:02d}.png",m["clean_sha"])
    freeze = load(HERE/"amplitude_fit.json",rp.FIT)
    pin(HERE/"amplitude.py",freeze["script"])
    check(m["key"] not in freeze["folds"][str(slot)]["keys"],"Scoring overlap")
    ident = dict(slot=slot,group=group,pos=pos,uid=m["uid"],dataset=m["dataset"],key=m["key"],
                 prep=digest(folder/"block_prep.npz"),rel=digest(arm/"rel_features.npz"),draft=digest(
                 folder/f"draft_sp/{pos:02d}.png"),pc_seed=m["pc_seed"],old=m["clean_sha"],panel=PANEL,
                 protocol=PROTOCOL,fit=rp.FIT,code=CODE)
    return ident,src,folder,key,pc


def projection_threshold(arm):
    cal = load(D/"frozen/cal64_frozen_thresholds.json",run.CAL)
    return cal["operating_points"]["plain_ddim50"][arm]["matched92"]["threshold"]


def initialize(slot,group):
    ident,src,folder,key_path,pc = config(slot,group)
    pos = ident["pos"]
    core,c1 = run.bind(slot)
    import stageC2_pgd_pc as c2
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    key = core.BlindGSPP.load(key_path,use_fast_gf2=True)
    channel = c1.make_channel_c1(rp.ARM)
    with np.load(folder/"block_prep.npz") as prep:
        sw,sn,reference,emb = (prep[f][pos] for f in ("sw","sn","zref_sp","emb_dsp"))
    with np.load(folder/"arms"/rp.ARM/"rel_features.npz") as rel:
        message = rel["h_true"][pos]
    check(np.array_equal(core.binarize_sscd(emb,q)[0],message),"Draft bits changed")
    pair = channel.embed(pos,key.k_prng,sw,sn,message)
    check(np.array_equal(pair["z_ref"],reference),"Reference latent mismatch")
    ms = c1.ModelSuite(load_dinov2=False,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC schedule")
    return ident,src,core,c1,ms,key,channel,q,pc,emb,message,pair


def evaluate(image,slot,seed,core,ms,key,channel,q,pc,emb,message):
    import probe as p
    import stageC2_pgd_pc as c2
    feat = ms.encode_sscd([image])[0]
    pur = ms.encode_sscd(c2.purify_batch_pc(ms,[image],base_seed=seed))[0]
    dr = c2.pc_drift_sscd(feat,pur,q)
    flag = bool(dr["ham_bits"]>pc["sscd_q128_ham_q99"] or dr["cos_drift"]>pc["sscd_cos_drift_q99"])
    states = p.trajectory(ms,[image])[0]
    check(np.isfinite(states).all(),"Nonfinite inversion")
    res = core.verify_sample_blind(states[-1],key,channel,is_dct_carrier=False,hash_mode="sscd",
            query_emb=feat,Q_proj=q,veto_before_ecc=False,thresholds_primary={"t94":ra.TH,"high":STRONG})
    check(not res["invalid_input"],"Invalid query")
    ok = bool(res["sign_detected"] and res["eligible_for_accept"])
    profile,score = None,None
    if ok:
        signs = res["sigma_hat"]
        ref = channel.embed(res["index_hat"],key.k_prng,signs,signs,res["h_dec"])["z_wm"]
        profile = p.profile(np.stack([core.latent_to_dct(v) for v in states]),core.latent_to_dct(ref))
        score = float(res["score_primary_raw"])
    margins = amp.margins(profile,ra.FIT["folds"][str(slot)]["rules"])
    low,high = [res["verdicts_primary"][k]=="Watermarked" and not flag for k in ("t94","high")]
    _,oracle,valid = core.score_sscd_sym_and_asym(message,feat,q)
    check(valid,"Invalid oracle")
    row = dict(rgb=sha256(image.tobytes()).hexdigest(),seed=seed,eligible=ok,score=score,profile=profile,
               margins=margins,drift=dr,pc=flag,low=low,high=high,
               low_veto=amp.predictions(low,margins)["two_state"],high_veto=amp.predictions(high,margins)["two_state"],
               draft_cos=float(feat@emb),hash_errors=int(np.sum(core.binarize_sscd(feat,q)[0]!=message)),
               bit_errors=None if res["h_dec"] is None else int(np.sum(res["h_dec"]!=message)),
               oracle=float(oracle))
    return row,states[-1]


def save(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open("xb") as f:
            image.save(f,format="PNG")
    with Image.open(path) as src:
        check(src.convert("RGB").tobytes()==image.tobytes(),"Changed image")
    return digest(path)


def main(slot,group):
    import fcntl
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ident,src,core,c1,ms,key,channel,q,pc,emb,message,pair = initialize(slot,group)
    dest = ROOT/group/str(slot)
    r = core.dct_radial_grid()
    old,new = [core.latent_to_dct(pair[name]) for name in ("z_ref","z_wm")]
    candidates = projected.variants(old,new,r)
    for name in VARIANTS:
        target = dest/(name+".json")
        path = dest/(name+".png")
        if target.exists():
            prev = json.loads(target.read_bytes())
            check(prev["identity"]==ident and prev["png"]==digest(path),"Checkpoint drift")
            continue
        w = candidates[name]
        z = core.dct_to_latent(w).astype(np.float32)
        check(name!="full" or np.allclose(z,pair["z_wm"],atol=1e-7),"Reconstruction")
        im = ms.generate_native([src["prompt"]],z[None],bs=1)[0]
        png = save(path,im)
        row,_ = evaluate(im,slot,ident["pc_seed"],core,ms,key,channel,q,pc,emb,message)
        run.publish(target,dict(identity=ident,name=name,png=png,energy=float(np.sum((w-old)**2)),
                    low_energy=float(np.sum((w[r<40]-old[r<40])**2)),clean=row))
        print(slot,name,row["draft_cos"],row["bit_errors"],row["score"],row["pc"],row["high_veto"],flush=True)
    print("COMPLETE",slot,group,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dry":
        for name in GROUPS:
            for s in range(4):
                print(name,s,config(s,name)[0]["uid"])
    else:
        main(int(sys.argv[1]),sys.argv[2])
