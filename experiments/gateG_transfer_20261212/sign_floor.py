"""Project a proposed latent onto fixed low frequencies and keyed magnitude floors."""
import numpy as np


def closest(old,new,low,forward,inverse,limit=512,tol=1e-8):
    """Dykstra projection in an orthonormal basis. Arrays are flat in spatial coordinates."""
    old,new = (np.asarray(x,dtype=np.float64) for x in (old,new))
    low = np.asarray(low,dtype=bool)
    if (old.shape!=new.shape or old.shape!=low.shape or old.ndim!=1 or
            not np.isfinite([old,new]).all() or not np.all(old*new>0)):
        raise ValueError("Expected nonzero templates with the same signs and compatible shapes")
    signs = np.sign(old)
    floor = .5*np.minimum(abs(old),abs(new))
    fixed = forward(old)
    x = new.copy()
    p = np.zeros_like(x)
    q = np.zeros_like(x)
    for step in range(1,limit+1):
        y = inverse(np.where(low,fixed,forward(x+p))).reshape(-1)
        p = (x+p)-y
        updated = signs*np.maximum(signs*(y+q),floor)
        q = (y+q)-updated
        delta = np.linalg.norm(updated-x)
        residual = np.linalg.norm(updated-y)
        x = updated
        if delta<=tol and residual<=tol:
            return x,step
    raise ArithmeticError("Constrained projection did not converge")


def main():
    import fcntl
    from pathlib import Path
    from PIL import Image
    import confirm
    import paired_imprint
    import projected
    import rebind
    import run
    from freeze import HERE,check,digest,load,pin
    plan,th,pc = run.inspect()
    uuid = confirm.authorized(0)
    lock = (confirm.ROOT/"worker-0.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(confirm.idle(0,uuid),"GPU busy")
    audit = load(HERE/"binding_audit.json",paired_imprint.AUDIT)
    sha = digest(Path(__file__))
    folder = HERE/"sign_floor"/sha[:16]
    folder.mkdir(exist_ok=True,parents=True)
    core,c1 = run.bind(0)
    import panel
    import stageC2_pgd_pc as c2
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC schedule drift")
    channel = c1.make_channel_c1(run.ARM)
    cut = plan["rule"]["readouts"]["two_state"]["source_min"]
    low = core.dct_radial_grid()<projected.RADIUS
    f,g = core.latent_to_dct,core.dct_to_latent
    results = []
    for slot,i in paired_imprint.CASES.items():
        ref = audit["projected"][slot]
        check(i==ref["index"] and ref["radius"]==projected.RADIUS,"Source mismatch")
        pin(HERE/"projected.py",ref["script"])
        root = confirm.ROOT/"confirm"/str(i)
        doc = load(root/"result.json",ref["source_sha"])
        meta = doc["identity"]
        bid = meta["bid"]
        arm = root/f"confirm100/block_{bid}/arms"/run.ARM
        key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",meta["key_sha"]))
        sw,sn,_ = key.encode_signs(0,np.random.default_rng(meta["release_seed"]))
        with np.load(arm/"rel_features.npz") as data:
            truth = data["h_true"][0]
        with Image.open(pin(arm/"images/00.png",doc["release"]["clean"])) as im:
            original = im.convert("RGB")
        payload = ms.encode_dinov2_128([original])[0]
        def encode(bits):
            return channel.embed(0,key.k_prng,sw,sn,bits)["z_wm"].ravel().astype(np.float64)
        a,b = encode(truth),encode(payload)
        naive = g(np.where(low,f(a),f(b))).ravel()
        check(abs(np.linalg.norm(naive-a)-ref["rows"]["projected"]["delta_norm"])<1e-6,"Template drift")
        x,steps = closest(a,b,low,f,g)
        def stats(u):
            return dict(sign_errors=int(np.count_nonzero(sw*u<=0)),low_error=float(np.linalg.norm(f(u-a)[low])),
                        target_error=float(np.linalg.norm(u-b)),mean_square=float(np.mean(u*u)))
        prompt = plan["cohorts"]["confirm"][i]["prompt"]
        image = ms.generate_native([prompt],x.reshape(1,4,64,64).astype(np.float32),bs=1)[0]
        png = folder/f"{i}.png"
        image.save(png)
        a1,b1 = ms.encode_sscd([original,image])
        info = dict(index=i,source_sha=ref["source_sha"],steps=steps,projected=stats(naive),
                    constrained=stats(x),fp16=stats(x.astype(np.float16).astype(float)),
                    png=digest(png),sscd=float(a1@b1),rows={})
        print(i,info,flush=True)
        for c in ("clean","jpeg25","blur3","median7"):
            query = image if c=="clean" else c1.apply_distortion(image,c,seed=700000+bid)
            seed = doc["rows"][c]["pc_seed"]
            r = run.evaluate(ms,core,c1,key,channel,query,pj,th,pc,plan["rule"],seed)
            info["rows"][c] = dict(decision=rebind.decision(r,cut),raw=r["raw"],drift=r["drift"],seed=seed)
            print(i,c,info["rows"][c],flush=True)
        run.publish(folder/f"{i}.json",info)
        results.append(info)
    run.publish(HERE/"sign_floor.json",dict(script=sha,audit=paired_imprint.AUDIT,rows=results))


if __name__=="__main__":
    main()
