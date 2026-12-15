"""Replay only pre-existing accepted Full-SSCD images on one idle GPU of 196."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np
import geometry as geo

HERE = Path(__file__).resolve().parent
BASE = Path("/data/liyanlei/watermark2_exp")
H = HERE.parent / "gateH_late_20261214"
G = HERE.parent / "gateG_transfer_20261212"
H_WORKER = "bb560b009360d106c071a282116c086541d8c0fe0df574f0748c256e3840d75a"
H_RESULT = "0665ff256fa91910f8010a80db378e7de55296e3de35c528ae526d2da1305aea"
DEV = "bb4c3100cb7172ef5bea43cf50c2a97004eac6e29f2b65d4aabbdf9cfda48292"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def panel(h, p, result):
    dev = json.loads(h.checked(G/"draft_results8.json", DEV))
    seen, keys = set(), set()
    for u in dev["units"]:
        m = u["id"]
        check(m["uid"] not in seen, "Repeated source")
        seen.add(m["uid"])
        keys.add(m["key"])
        slot = m["slot"]
        root = Path(m["group"])/str(slot)
        data = u["variants"]["full"]
        for c, r in data["rows"].items():
            if not r["low"]:
                continue
            if c == "clean":
                path = G/"draft_lock"/m["code"][:16]/root/"full.png"
                png = data["png"]
            else:
                path = G/"draft_pair"/dev["paired"][:16]/root/("full_"+c+".png")
                png = data["evidence"][c]["png"]
            yield ("dev", m, c, path, png, r, dev["points"]["low"], p.location("C", slot)[1], None)
    check(len(seen)==8 and len(keys)==4, "Development identities")
    ref = {(a["uid"], a["condition"]): a for a in result["decisions"]}
    for name, m, cut, data in h.sources():
        check(m["key"] not in keys and m["uid"] not in seen, "Panel overlap")
        seen.add(m["uid"])
        keys.add(m["key"])
        root = G/name/m["code"][:16]/str(m["slot"])
        for c in h.CONDS:
            item = data[c]
            r = item["row"]
            if not r["raw"]["accept"]:
                continue
            record = dict(pc=r["pc"], rgb=r["rgb"], score=r["raw"]["score"])
            yield ("test", m, c, root/("full_"+c+".png"), item["png"], record, cut,
                   None, ref.pop((m["uid"], c)))
    check(not ref and len(keys)==12 and len(seen)==16, "Incomplete panel")


def main(gpu, plan_id):
    if sys.platform != "linux" or HERE != BASE/"gateI_blind_20261214" or gpu not in range(4):
        raise RuntimeError("Requires 196")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import fcntl
    from PIL import Image
    check(digest(HERE/"plan.json")==plan_id, "Plan hash")
    plan = json.loads((HERE/"plan.json").read_bytes())
    for name, pin in plan["files"].items():
        check(digest(HERE/name)==pin, "Changed "+name)
    check(digest(H/"screen196.py")==H_WORKER, "Previous screen")
    check(digest(G/"run.py")=="79501ef137c1395575aed3d25c301acc223b8a65ecd0d4fb5de94e74f1412ca7", "Loader")
    sys.path[:0] = [str(H), str(G)]
    import screen196 as h
    import run
    run.inspect()
    import probe as p
    run.pin(Path(p.__file__), "0185722e0c9deb834f1cfc0645d02dcfabf29007512543f005cc5783c9b9e73f")
    run.pin(Path(p.__file__).with_name("schedule.py"),
            "f1290a1d349dbacad2583714824847f910a0efebb42f9ba28644d8bf423811ab")
    old = json.loads(h.checked(H/"screen"/H_WORKER[:16]/"screen_result.json", H_RESULT))
    todo = list(panel(h, p, old))
    check(len(todo)==56 and len({v[4] for v in todo})==56, "Coverage")
    output = HERE/plan_id[:16]
    output.mkdir(exist_ok=True)
    lock = (output/"worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    glock = (G/run.PLAN[:16]/f"worker-{gpu}.lock").open("a")
    fcntl.flock(glock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for _, m, c, path, png, r, _, kp, _ in todo:
        run.pin(path, png)
        if kp is not None:
            run.pin(kp, m["key"])
        check(not r["pc"], "Archived PC failure")
    print("Checked all archived images", flush=True)
    core, c1 = run.bind(gpu)
    _, _, _, q = c1.load_frozen_manifest_and_projs()
    channel = c1.make_channel_c1("tripwire_full_sscd_128")
    check(channel.kind=="tripwire_full" and not channel.is_dct, "Wrong carrier")
    ms = c1.ModelSuite(load_dinov2=True, load_lpips=False)
    p.TIMES = geo.TIMES
    rules = h.replay.load("amplitude_fit")["folds"]["all"]["rules"]
    banks = [geo.bank(j, int(((geo.RADIUS>=lo)&(geo.RADIUS<hi)).sum()))
             for j,(lo,hi) in enumerate(geo.BANDS)]
    rows, ids, loaded = [], {}, {}
    for panel_name, m, cond, path, png, r, cut, kp, prior in todo:
        uid = m["uid"]
        if uid not in loaded:
            if kp is None:
                c1.OUT_C1 = path.parent
                kid = f"draft_four_{m['slot']}"
                run.pin(c1.key_file_path(kid), m["key"])
                loaded[uid] = c1.load_existing_key(kid)
            else:
                loaded[uid] = core.BlindGSPP.load(kp, use_fast_gf2=True)
        key = loaded[uid]
        with Image.open(path) as im:
            image = im.convert("RGB")
        check(sha256(image.tobytes()).hexdigest()==r["rgb"], "RGB")
        states = p.trajectory(ms, [image])[0]
        feat = ms.encode_sscd([image])[0]
        v = core.verify_sample_blind(states[-1], key, channel, is_dct_carrier=False,
                hash_mode="sscd", query_emb=feat, Q_proj=q, veto_before_ecc=False,
                thresholds_primary={"cut": cut})
        delta = abs(float(v["score_primary_raw"])-r["score"])
        check(not v["invalid_input"] and v["verdicts_primary"]["cut"]=="Watermarked"
              and delta < 1e-6, "Baseline did not reproduce")
        identity = (v["index_hat"], v["sigma_hat"].tobytes(), v["h_dec"].tobytes())
        same = identity == ids.setdefault(uid, identity)
        k = geo.split(core, channel, key, v)
        z = np.stack([core.latent_to_dct(t) for t in states])
        profile = p.profile(z[[geo.TIMES.index(t) for t in geo.OLD]], k[0])
        e, a, l = h.replay.margins(profile, rules)
        passed = h.late.accepts(True, e, a, l)
        if prior is not None:
            check(passed==prior["combined"] and np.allclose([e,a,l],
                  [prior["early_margin"],prior["amplitude_margin"],prior["late_score"]],
                  rtol=0,atol=1e-6), "Gate H drift")
        try:
            readings = geo.measure(z, k, banks)
        except geo.Degenerate as exc:
            readings = dict(unavailable=str(exc))
        row = dict(panel=panel_name, uid=uid, block=m["slot"], condition=cond, png=png,
                   same_blind_tuple=same, score_delta=delta, semantic=float(v["score_primary_raw"]),
                   snr=float(v["snr_hat"]), early=e, amplitude=a, late=l, gate_h=passed, **readings)
        run.publish(output/f"{uid}_{cond}.json", row)
        rows.append(row)
        print(len(rows), uid, cond, "valid" if "features" in row else "fallback", flush=True)
    import torch
    doc = dict(plan=plan_id, gpu=gpu, device=torch.cuda.get_device_name(0),
               numpy=np.__version__, torch=str(torch.__version__), python=sys.version.split()[0], rows=rows)
    run.publish(output/"measurements.json", doc)
    print("DONE", digest(output/"measurements.json"), flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu", type=int, choices=range(4), required=True)
    cli.add_argument("--plan", required=True)
    args = cli.parse_args()
    main(args.gpu, args.plan)
