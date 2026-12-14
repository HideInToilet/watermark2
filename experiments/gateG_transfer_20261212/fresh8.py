"""Fixed eight-unit screen of the complete issuer rule, without forgery optimization."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import confirm
import run
import projected
import trigger
import audit
from freeze import HERE, check, digest, pin

IDS = tuple(range(24,32))
CONDITIONS = ("clean","erasing25")
TRIGGER = "c5a486b3916a66b0b9805d776a4a85f3a43231ae392dcd974f81a807c290168c"
PROJ = "3ab9800326fa4253912ba3a7b7c051080cccfe18084126baa49cfdea177cc74d"


def select(score,threshold,generate):
    if not np.isfinite(score) or not np.isfinite(threshold):
        raise ValueError("Invalid score")
    if score>=threshold:
        return False,None
    new = float(generate())
    check(np.isfinite(new),"Invalid retry")
    return new>=threshold,new


def main(slot):
    import fcntl
    plan,th,pc = run.inspect()
    uuid = confirm.authorized(slot)
    lock = (confirm.ROOT/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(slot,uuid),"GPU busy")
    pin(HERE/"trigger.py",TRIGGER)
    pin(HERE/"projected.py",PROJ)
    core,c1 = run.bind(slot)
    import smoke
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC schedule")
    ch = c1.make_channel_c1(run.ARM)
    sha = digest(Path(__file__))
    for i in IDS[slot::4]:
        bid = 6000+i
        root = HERE/"fresh8"/str(i)
        root.mkdir(exist_ok=True,parents=True)
        check(not (confirm.ROOT/"confirm"/str(i)).exists(),"Caption already used")
        check(not (root/"result.json").exists(),"Completed")
        source = plan["cohorts"]["confirm"][i]
        seed = 2026120800+bid
        c1.OUT_C1 = root
        name = f"confirm_block_{bid}"
        keypath = c1.key_file_path(name)
        check(keypath.is_file() or not (root/"identity.json").exists(),"Lost committed key")
        key = c1.get_or_create_key(name)
        identity = dict(index=i,uid=source["uid"],slot=slot,key_sha=digest(keypath),script=sha,
                        seed=seed,threshold=th,plan=run.PLAN,trigger=TRIGGER,projection=PROJ)
        run.publish(root/"identity.json",identity)
        releases,sw,pay,truth,_,_ = smoke.generate_releases(ms,core,c1.CORE_ARMS[run.ARM],ch,key,
                                                           [source],None,seed)
        old = releases[0]
        old.save(root/"original.png")
        query = ms.encode_dinov2_128([old])[0]
        initial = trigger.consistency(core,pj,truth[0],query)
        images = {"original":old}
        def retry():
            written,sn,data = key.encode_signs(0,np.random.default_rng(seed))
            check(np.array_equal(sw[0],written) and np.array_equal(pay[0],data),"Seed mismatch")
            def template(bits):
                return core.latent_to_dct(ch.embed(0,key.k_prng,written,sn,bits)["z_wm"])
            w = projected.variants(template(truth[0]),template(query),core.dct_radial_grid())["projected"]
            z = core.dct_to_latent(w).astype(np.float32)
            candidate = ms.generate_native([source["prompt"]],z[None],bs=1)[0]
            candidate.save(root/"candidate.png")
            images["candidate"] = candidate
            return trigger.consistency(core,pj,query,ms.encode_dinov2_128([candidate])[0])
        changed,retry_score = select(initial,th,retry)
        np.savez_compressed(root/"messages.npz",draft=truth[0],first=query)
        filenames = {k:digest(root/(k+".png")) for k in images}
        info = dict(identity=identity,initial=initial,retry=retry_score,changed=changed,files=filenames)
        run.publish(root/"selection.json",info)
        print("ISSUED",i,initial,retry_score,changed,flush=True)
        rows = {}
        for label,image in images.items():
            rows[label] = {}
            for c in CONDITIONS:
                img = image if c=="clean" else c1.apply_distortion(image,c,seed=700000+bid)
                seed_pc = 900000+20*bid+audit.CONDITIONS.index(c)
                r = run.evaluate(ms,core,c1,key,ch,img,pj,th,pc,plan["rule"],seed_pc)
                r["rgb"] = panel.p.sha256(img.tobytes()).hexdigest()
                out = audit.replay(r,plan["rule"],th,pc["dinov2_128_ham_q99"])
                rows[label][c] = r
                print(i,label,c,out["base"],out["source_only"],flush=True)
        run.publish(root/"result.json",dict(**info,rows=rows))
        print("COMPLETE",i,digest(root/"result.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--slot",type=int,choices=range(4),required=True)
    main(p.parse_args().slot)
