"""Four new independent keys. Paired SD 2.1 releases and the unchanged Gate C edits and Reprompt."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

import draft_read_audit as audit
from draft_read_audit import d,p,a,run,check,digest,pin,load,HERE
from freeze import ASSETS

SOURCES = "fea157c140761b7d5ae444b95c67380a6aac7f8f879834b6f87781b0a484addb"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_four"/CODE[:16]
DCT = "dct_tail_r24_2048_128"
ARMS = {"full":d.rp.ARM,"projected":d.rp.ARM,"dct":DCT,"appd":run.ARM}
CUT = dict(full=d.ra.TH,projected=d.ra.TH,dct=d.STRONG,appd=25.30360835826584)
DINO_PC = 9.120000000000061


def config():
    pin(HERE/"run.py","79501ef137c1395575aed3d25c301acc223b8a65ecd0d4fb5de94e74f1412ca7")
    pin(HERE/"draft_read_audit.py","7c77ea16b6b68d89df5fbf95b1234a4210db6f660ae683ce728a8375ae90f498")
    for script,expected in [("draft_lock",p.SOURCE),("draft_pair",a.PAIR),("draft_read",audit.READ),
                            ("draft_band",audit.BAND),("projected",d.ISSUER)]:
        pin(HERE/(script+".py"),expected)
    cfg = load(HERE/"draft_sources.json",SOURCES)
    pin(HERE/"draft_sources.py",cfg["script"])
    check(cfg["protocol"]==d.PROTOCOL and cfg["plan"]==run.PLAN,"Protocol")
    return cfg


def identity(slot,source,key):
    return dict(slot=slot,uid=source["uid"],key=key,sources=SOURCES,code=CODE,seed=2026121400+slot,
                edit_seed=78000+slot,pc_seed=1800000+100*slot,reprompt=slot)


def passes(score,threshold,flag,veto=False):
    return score is not None and score>=threshold and not flag and not veto


def evaluate(core,ms,c2,key,ch,im,name,seed,q,pj,truth):
    import draft_band
    pur = c2.purify_batch_pc(ms,[im],base_seed=seed)
    y = ms.invert_plain_ddim([im],bs=1)[0]
    check(np.isfinite(y).all(),"Inversion")
    if name=="appd":
        feat = ms.encode_dinov2_128([im])[0]
        dr = c2.pc_drift_dinov2(feat,ms.encode_dinov2_128(pur)[0])
        pc = dr["ham_bits"]>DINO_PC
        kwargs = dict(hash_mode="dinov2_128",query_bits=feat,p_j=pj)
        oracle = core.score_tripwire_weighted_llr(truth,feat,pj)
    else:
        feat = ms.encode_sscd([im])[0]
        dr = c2.pc_drift_sscd(feat,ms.encode_sscd(pur)[0],q)
        pc = dr["ham_bits"]>a.PC["ham"] or dr["cos_drift"]>a.PC["cos"]
        kwargs = dict(hash_mode="sscd",query_emb=feat,Q_proj=q)
        oracle = core.score_sscd_sym_and_asym(truth,feat,q)
    res = core.verify_sample_blind(y,key,ch,is_dct_carrier=name=="dct",veto_before_ecc=name=="dct",
                                   thresholds_primary={"cut":CUT[name]},**kwargs)
    check(not res["invalid_input"] and oracle[2],"Invalid query")
    def summary(msg,score,veto):
        return dict(errors=None if msg is None else int(np.sum(msg!=truth)),score=score,
                    accept=passes(score,CUT[name],pc,veto))
    veto = bool(res["veto_triggered"])
    score = float(res["score_primary_raw"]) if res.get("score_valid") else None
    raw = summary(res["h_dec"],score,veto)
    check(raw["accept"]==((res["verdicts_primary"]["cut"]=="Watermarked") and not pc),"Verifier drift")
    row = dict(rgb=sha256(im.tobytes()).hexdigest(),seed=seed,sign=bool(res["sign_detected"]),
               drift=dr,pc=pc,veto=veto,oracle=float(oracle[1]),raw=raw)
    if name=="projected":
        pred,gain = draft_band.decode(core,key,ch,y,res,feat,q)
        row["gain"] = gain
        row["band"] = summary(*(pred if pred is not None else (None,None)),False)
    return row


def main(slot):
    import fcntl
    cfg = config()
    source = cfg["sources"][slot]
    _,th,pc = run.inspect()
    check(th==CUT["appd"] and pc["dinov2_128_ham_q99"]==DINO_PC and d.projection_threshold(DCT)==CUT["dct"]
          and pc["sscd_q128_ham_q99"]==a.PC["ham"] and pc["sscd_cos_drift_q99"]==a.PC["cos"],"Thresholds")
    lock = (HERE/run.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    root = ROOT/str(slot)
    root.mkdir(parents=True,exist_ok=True)
    check(not (root/"done.json").exists(),"Finished")
    core,c1 = run.bind(slot)
    import stageC2_pgd_pc as c2
    import panel
    _,_,_,q = c1.load_frozen_manifest_and_projs()
    _,_,pj = panel.params()
    c1.OUT_C1 = root
    kid = f"draft_four_{slot}"
    kp = c1.key_file_path(kid)
    check(kp.is_file() or not (root/"id.json").exists(),"Lost committed key")
    key = c1.get_or_create_key(kid)
    m = identity(slot,source,digest(kp))
    run.publish(root/"id.json",m)
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"Schedule")
    sw,sn,_ = key.encode_signs(0,np.random.default_rng(m["seed"]))
    ref = sw * core.keyed_mag_streams(0,key.k_prng,d=16384)[0]
    def generate(z):
        return ms.generate_native([source["prompt"]],z.astype(np.float32)[None],bs=1)[0]
    drafts = {}
    for kind,z in (("spatial",ref.reshape(4,64,64)),("dct",core.dct_to_latent(ref))):
        drafts[kind] = generate(z)
        d.save(root/(kind+"_draft.png"),drafts[kind])
    truth = {k:core.binarize_sscd(ms.encode_sscd([im]),q)[0] for k,im in drafts.items()}
    truth["appd"] = ms.encode_dinov2_128([drafts["spatial"]])[0]
    prompt = load(ASSETS/"protocol.json",d.PROTOCOL)["reprompt_i2p_200"][m["reprompt"]]["prompt"]
    files = {}
    for names in (("full","projected"),("dct","appd")):
        images,channels,messages = {},{},{}
        for name in names:
            ch = channels[name] = c1.make_channel_c1(ARMS[name])
            msg = messages[name] = truth[name if name in ("appd","dct") else "spatial"]
            pair = ch.embed(0,key.k_prng,sw,sn,msg)
            z = pair["z_wm"]
            if name=="projected":
                parts = d.projected.variants(core.latent_to_dct(pair["z_ref"]),core.latent_to_dct(z),
                                             core.dct_radial_grid())
                z = core.dct_to_latent(parts["projected"])
            images[name] = generate(z)
        clean = list(images.values())
        inv = ms.invert_plain_ddim(clean,bs=2).astype(np.float32)
        check(np.isfinite(inv).all(),"Paired inversion")
        for j,c in enumerate(p.CONDS):
            if j==0:
                batch = clean
            elif j<=3:
                batch = [c1.apply_distortion(im,c,seed=m["edit_seed"]) for im in clean]
            else:
                batch = ms.generate_native([prompt]*2,inv,bs=2,use_sd15=c=="reprompt_sd15")
            for name,im in zip(names,batch,strict=True):
                tag = name+"_"+c
                png = d.save(root/(tag+".png"),im)
                path = root/(tag+".json")
                row = evaluate(core,ms,c2,key,channels[name],im,name,m["pc_seed"]+j,q,pj,messages[name])
                run.publish(path,dict(id=m,arm=name,condition=c,png=png,row=row))
                files[tag] = digest(path)
                print("ROW",slot,name,c,row["raw"]["accept"],row.get("band",{}).get("accept"),flush=True)
    run.publish(root/"done.json",dict(id=m,files=files))
    print("COMPLETE",slot,flush=True)


if __name__=="__main__":
    main(int(sys.argv[1]))
