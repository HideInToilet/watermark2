"""Small paired comparison of published geometry scores using recorded and blind latents."""
from pathlib import Path

import numpy as np
from PIL import Image

import confirm
import run
import timing
import two_state as ts
from freeze import HERE,check,digest,load,pin

SCREEN = "736f46c9f4a61f63f0aaea7288273bf4c645fc156b3f26160184aa5461ad2019"
GEOMETRY = "cc517f7b72c5c781e2680647efe980c393924ca20e1d6e8886a6f39736bf91bc"
CONDITIONS = ("clean","jpeg25","erasing25","s150")


def main():
    import fcntl
    plan,th,_ = run.inspect()
    uuid = confirm.authorized(0)
    lock = (confirm.ROOT/"worker-0.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(0,uuid),"GPU busy")
    pin(HERE/"geometry.py",GEOMETRY)
    pin(HERE/"timing.py","21dd1943466aa9bda99a17beb27427b06cb7df9e858d8f1cd36de48eea68a4a0")
    pin(HERE/"two_state.py","886662d72eb8047e0956c7222d8980c90139f0999691c7bdff4c984b41d10fcf")
    import geometry
    check(Path(geometry.__file__).resolve()==HERE/"geometry.py","Wrong geometry module")
    selected = load(HERE/"screen23.json",SCREEN)["units"][:8]
    check([u["index"] for u in selected]==list(range(8)), "Expected contiguous prefix")
    core,c1 = run.bind(0)
    import panel
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    channel = c1.make_channel_c1(run.ARM)
    script = digest(Path(__file__))
    work = HERE/"geometry_probe"/script[:16]
    rows = []
    for unit in selected:
        i = unit["index"]
        root = confirm.ROOT/"confirm"/str(i)
        doc = load(root/"result.json",unit["sha"])
        bid = 6000+i
        arm = root/f"confirm100/block_{bid}/arms"/run.ARM
        key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",doc["identity"]["key_sha"]))
        sw,sn,pay = key.encode_signs(0,np.random.default_rng(doc["identity"]["release_seed"]))
        with np.load(arm.parent.parent/"block_prep.npz") as prep:
            check(np.array_equal(sw,prep["sw"][0]) and np.array_equal(pay,prep["pay"][0]),"Seed mismatch")
        with np.load(arm/"rel_features.npz") as rel:
            truth = rel["h_true"][0]
        actual = channel.embed(0,key.k_prng,sw,sn,truth)["z_wm"]
        with Image.open(pin(arm/"images/00.png",doc["release"]["clean"])) as im:
            clean = im.convert("RGB")
        with Image.open(pin(arm/"imprint_live/sibling_imprint/00_s150.png",doc["fidelity"]["sha256_s150"])) as im:
            forgery = im.convert("RGB")
        for cond in CONDITIONS:
            ref = doc["rows"][cond]
            image = clean if cond=="clean" else forgery if cond=="s150" else c1.apply_distortion(
                clean,cond,seed=700000+bid)
            rgb = panel.p.sha256(image.tobytes()).hexdigest()
            check(rgb==ref["rgb"],"Wrong RGB")
            dest = work/f"{i}_{cond}.json"
            if dest.exists():
                import json
                saved = json.loads(dest.read_bytes())
                check((saved["index"],saved["condition"],saved["source_sha"],saved["rgb"])==
                      (i,cond,unit["sha"],rgb),"Checkpoint mismatch")
                rows.append(saved)
                continue
            x,y = timing.invert(ms,image)
            def features(template):
                profile = ts.measure(*(core.latent_to_dct(z) for z in (x,y,template)))
                return dict(gcos=geometry.gcos(template,y),lspd=geometry.lspd(template,y),
                            two_state=float(profile@ts.WEIGHTS))
            bits = ms.encode_dinov2_128([image])[0]
            v = core.verify_sample_blind(y,key,channel,is_dct_carrier=False,hash_mode="dinov2_128",
                query_bits=bits,p_j=pj,veto_before_ecc=False,thresholds_primary={"matched92":th})
            blind = None
            check(not v["invalid_input"],"Invalid input")
            if v["sign_detected"] and v["eligible_for_accept"]:
                signs = v["sigma_hat"]
                blind = features(channel.embed(v["index_hat"],key.k_prng,signs,signs,v["h_dec"])["z_wm"])
            matched = v["verdicts_primary"]["matched92"]==ref["raw"]
            rows.append(dict(index=i,source_sha=unit["sha"],condition=cond,rgb=rgb,actual=features(actual),
                        blind=blind,verdict_match=matched,reference_score=ref["scores"].get("two_state"),
                        base=ref["base"]))
            run.publish(dest,rows[-1])
            print(i,cond,matched,blind,flush=True)
    run.publish(HERE/"geometry8.json",dict(script=digest(Path(__file__)),geometry=GEOMETRY,screen=SCREEN,
                plan=run.PLAN,rows=rows))


if __name__=="__main__":
    main()
