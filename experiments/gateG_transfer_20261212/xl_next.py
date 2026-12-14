"""Four second-position AppD images. Recompute both decisions on a common endpoint."""
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
import xl_transfer as x
from xl_audit import PROBE
from freeze import HERE, check, digest, load, pin
import two_state as ts

FIT = "9cb5c9eab05d29e619312823e2775f40e2f7d1fdd5f6f5c32149cb366f545d99"
RULE = load(HERE/"benign_fit.json",FIT)["methods"]["positive"]
ARM = x.ARMS[0]
CASES = (45229,135410,109313,468245)


def decide(base,profile):
    if profile is None:
        return dict(frozen=None,positive=None,keep=False,rescue=False,combined=False)
    v = np.asarray(profile)
    check(v.shape==(14,) and np.isfinite(v).all() and np.max(np.abs(v))<=1.000001,"Bad profile")
    a,b = float(v@ts.WEIGHTS),float(v@RULE["weights"])
    keep = bool(base and a>=ts.CUTOFF)
    rescue = bool(base and b>=RULE["cutoffs"]["all_edits"])
    return dict(frozen=a,positive=b,keep=keep,rescue=rescue,combined=keep or rescue)


def repeat(slot):
    import fcntl
    lock = (HERE/ts.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin(HERE/"xl_transfer.py",PROBE)
    e,host,run,cal,key,name = x.inspect(slot)
    from experiments.gateE_sdxl_dct128 import runtime,panel
    import run as g
    queue = load(x.E/"inputs/queue.json",x.QUEUE)
    check(tuple(r["uid"] for r in queue["cohorts"]["confirm32"][1::8])==CASES,"Queue")
    uid = CASES[slot]
    prefix = Path(name)/str(uid)/ARM
    src = x.ROOT/"confirmation/inputs/jobs"/prefix/"release.png"
    with Image.open(src) as img:
        rgb = img.convert("RGB")
    paths,variant,projection,versions,upstream = e.static_preflight(Namespace(
        asset_lock=x.E/"inputs/asset_lock.json",asset_lock_sha=x.LOCK))
    check(versions==run["versions"] and upstream==run["upstream_sha256"],"Runtime drift")
    e.assets.require_idle_gpu(host,slot)
    rt = runtime.SDXLRuntime(paths,variant,run["dtype"],e.assets.UPSTREAM)
    worker = panel.Panel(queue,None,None,run["key_sha256"],runtime=rt,keys={name:key},projection=projection)
    code = digest(Path(__file__))
    for c in x.CONDS:
        path = x.ROOT/"confirmation/confirm-core/jobs"/prefix/(c+".json")
        old = e.read(path)
        ident = old["identity"]
        check(ident["key_sha256"]==run["key_sha256"][name] and ident["release_sha256"]==digest(src)
              and ident["calibration_sha256"]==x.CAL and ident["arm"]==ARM and
              e.config_sha256(old["data"])==old["data_sha256"],"Record drift")
        image = rgb if c=="clean" else runtime.distort(rgb,c,panel.seed_for(c,uid))
        rgb_sha = sha256(panel.png_bytes(image)).hexdigest()
        check(rgb_sha==old["data"]["outcome"]["image_sha256"],"RGB mismatch")
        endpoints = []
        invert = rt.invert
        def observe(im):
            endpoints.append(invert(im))
            return endpoints[-1]
        rt.invert = observe
        try:
            stats,feat = x.readout(rt,image,ARM,key,e.carrier)
        finally:
            rt.invert = invert
        z, = endpoints
        baseline = worker.score(ARM,z,name,worker.purified_features(image,uid,c),cal["weights"])
        for k in ("index_hat","raw_matches"):
            check(baseline[k]==stats[k],"Decode inconsistency")
        base = bool(panel.decision(ARM,baseline,cal)["accepted"])
        meta = dict(slot=slot,uid=uid,condition=c,arm=ARM,image=rgb_sha,source_sha=digest(path),
                    code=code,fit=FIT,plan=ts.PLAN)
        record = dict(identity=meta,base=base,baseline=baseline,decision=decide(base,feat),
                      profile=None if feat is None else feat.tolist())
        g.publish(HERE/"xl_probe"/code[:16]/f"{slot}_{c}.json",record)
        print("PAIRED",slot,c,base,record["decision"],flush=True)


def audit():
    import run as g
    code = digest(Path(__file__))
    sys.path.insert(0,str(x.E/"recovery_20261212"))
    import replay
    cal = load(x.ROOT/"calibration.json",x.CAL)
    rows = []
    for i,uid in enumerate(CASES):
        for c in x.CONDS:
            path = HERE/"xl_probe"/code[:16]/f"{i}_{c}.json"
            r = json.loads(path.read_bytes())
            m = r["identity"]
            check((m["slot"],m["uid"],m["condition"],m["arm"],m["code"],m["fit"],m["plan"])==
                  (i,uid,c,ARM,code,FIT,ts.PLAN),"Identity")
            prior = x.ROOT/f"confirmation/confirm-core/jobs/block_{i}"/str(uid)/ARM/(c+".json")
            old = load(prior,m["source_sha"])["data"]["outcome"]
            check(m["image"]==old["image_sha256"],"Image mismatch")
            r["archive_reason"] = replay.reason(ARM,old["stats"],cal)
            r["reason"] = replay.reason(ARM,r["baseline"],cal)
            check(r["base"]==(r["reason"]=="accepted") and r["decision"]==decide(r["base"],r["profile"]),"Decision")
            print(i,c,r["archive_reason"],r["reason"],r["decision"])
            rows.append(r)
    g.publish(HERE/"xl_next.json",dict(code=code,rows=rows))


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit()
    else:
        repeat(int(sys.argv[1]))
