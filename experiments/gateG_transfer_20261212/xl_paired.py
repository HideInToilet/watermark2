"""Repeat the four SDXL AppD occlusions. Both decisions share one inversion."""
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
import json
import sys
from PIL import Image
import xl_transfer as x
from xl_audit import PROBE
from freeze import HERE, check, digest, load, pin
import two_state as ts

ARCHIVE = "86da7d957392bcdcf725adf4ba5c565a71e6fd14c88c23382811d963e93f9ff2"
ARM, COND = x.ARMS[0], "erasing25"


def prior(slot):
    pin(HERE/"xl_transfer.py", PROBE)
    rows = load(HERE/"xl_transfer.json",ARCHIVE)["rows"]
    row, = [r for r in rows if (r["identity"]["slot"],r["identity"]["arm"],r["identity"]["condition"])
            == (slot,ARM,COND)]
    return row


def repeat(slot):
    import fcntl
    lock = (HERE/ts.PLAN[:16]/f"worker-{slot}.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old = prior(slot)
    e,host,run,cal,key,name = x.inspect(slot)
    from experiments.gateE_sdxl_dct128 import runtime,panel
    import run as g
    uid = x.CASES[slot]
    prefix = Path(name)/str(uid)/ARM
    src = x.ROOT/"confirmation/inputs/jobs"/prefix/"release.png"
    with Image.open(src) as img:
        image = runtime.distort(img.convert("RGB"),COND,panel.seed_for(COND,uid))
    check(sha256(panel.png_bytes(image)).hexdigest()==old["identity"]["image"],"RGB mismatch")
    archived = load(x.ROOT/"confirmation/confirm-core/jobs"/prefix/(COND+".json"),
                    old["identity"]["source_sha"])["data"]["outcome"]["stats"]
    paths,variant,projection,versions,upstream = e.static_preflight(Namespace(
        asset_lock=x.E/"inputs/asset_lock.json",asset_lock_sha=x.LOCK))
    check(versions==run["versions"] and upstream==run["upstream_sha256"],"Runtime drift")
    e.assets.require_idle_gpu(host,slot)
    rt = runtime.SDXLRuntime(paths,variant,run["dtype"],e.assets.UPSTREAM)
    queue = load(x.E/"inputs/queue.json",x.QUEUE)
    worker = panel.Panel(queue,None,None,run["key_sha256"],runtime=rt,keys={name:key},projection=projection)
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
    baseline = worker.score(ARM,z,name,worker.purified_features(image,uid,COND),cal["weights"])
    for k in ("index_hat","raw_matches"):
        check(baseline[k]==stats[k],"Decode inconsistency")
    base = bool(panel.decision(ARM,baseline,cal)["accepted"])
    score = float(feat@ts.WEIGHTS) if feat is not None else None
    record = dict(identity=old["identity"],code=digest(Path(__file__)),prior=ARCHIVE,
                  base=base,score=score,keep=base and score is not None and score>=ts.CUTOFF,
                  profile=None if feat is None else feat.tolist(),
                  baseline=baseline,archived=archived)
    g.publish(HERE/"xl_probe"/record["code"][:16]/f"{slot}.json",record)
    print("PAIRED",slot,base,score,record["keep"],flush=True)


def audit():
    import run as g
    code = digest(Path(__file__))
    records = [json.loads((HERE/"xl_probe"/code[:16]/f"{i}.json").read_bytes()) for i in range(4)]
    sys.path.insert(0,str(x.E/"recovery_20261212"))
    import replay
    cal = load(x.ROOT/"calibration.json",x.CAL)
    for i,r in enumerate(records):
        old = prior(i)
        check(r["code"]==code and r["prior"]==ARCHIVE and r["identity"]==old["identity"],"Identity")
        check(r["base"]==(replay.reason(ARM,r["baseline"],cal)=="accepted"),"Decision mismatch")
        check(old["base"]==(replay.reason(ARM,r["archived"],cal)=="accepted"),"Archive mismatch")
        print(i,old["base"],r["base"],r["keep"],r["score"],r["baseline"]["raw_matches"]-r["archived"]["raw_matches"])
    g.publish(HERE/"xl_paired.json",dict(code=code,rows=records))


if __name__=="__main__":
    if sys.argv[1]=="audit":
        audit()
    else:
        repeat(int(sys.argv[1]))
