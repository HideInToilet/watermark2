"""Eight saved Full-SSCD sources on 196. Reuse prior decisions and verify accepted inputs only."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import sys
import numpy as np

if __package__:
    from . import late, replay
else:
    import late, replay

ARCHIVES = {
    "draft_four": "7ef31afed3772f505a538ca490d2e7e3488f1664d05b7737c0640ef200311803",
    "draft_next": "054dc5a186b8834c1672bc382aa3f4020a14fe72932c1bb4c3ee2c6903a7dced",
}
RULE = "a13cc12e28495c2f219da757637f39171002602380d662c41bd9d952879d8297"
REPLAY = "cf408fdf32cbd2140a6bd4477a4f9e4a923775a1179d84e65b07e0690e4dbb1f"
CONDS = ("clean", "jpeg25", "blur3", "erasing25", "reprompt_sd21", "reprompt_sd15")
BASE = Path("/data/liyanlei/watermark2_exp")
HERE = Path(__file__).resolve().parent
G = replay.G
WORKER = sha256(Path(__file__).read_bytes()).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("File changed " + path.name)
    return raw


def sources():
    checked(HERE / "late.py", RULE)
    checked(HERE / "replay.py", REPLAY)
    fit = replay.load("amplitude_fit")["folds"]["all"]
    keys, uids = set(fit["keys"]), set()
    for name, digest in ARCHIVES.items():
        doc = json.loads(checked(G / (name+".json"), digest))
        for unit in doc["units"]:
            m = unit["id"]
            if m["key"] in keys or m["uid"] in uids:
                raise ValueError("Source or key overlap")
            keys.add(m["key"])
            uids.add(m["uid"])
            data = unit["arms"]["full"]
            if set(data) != set(CONDS):
                raise ValueError("Incomplete archived panel")
            yield name, m, doc["cuts"]["full"], data
    if len(uids) != 8:
        raise ValueError("Missing archived unit")


def reduce_panel(entries):
    expected = list(sources())
    if len(entries) != len(expected):
        raise ValueError("Missing results")
    rules = replay.load("amplitude_fit")["folds"]["all"]["rules"]
    counts = {k: dict(base=0, previous=0, combined=0) for k in CONDS}
    failures = []
    for result, (name, m, _, data) in zip(entries, expected):
        if (result["worker"], result["archive"], result["id"]) != (WORKER, name, m):
            raise ValueError("Result identity drift")
        needed = {c for c in CONDS if data[c]["row"]["raw"]["accept"]}
        if set(result["profiles"]) != needed:
            raise ValueError("Incomplete positive set")
        for c in needed:
            entry = result["profiles"][c]
            if entry["png"] != data[c]["png"]:
                raise ValueError("Image drift")
            e, a, l = replay.margins(entry["profile"], rules)
            new = late.accepts(True, e, a, l)
            counts[c]["base"] += 1
            counts[c]["previous"] += int(e >= 0 and a >= 0)
            counts[c]["combined"] += int(new)
            if new == c.startswith("reprompt"):
                failures.append([m["uid"], c])
    # A diagnostic can advance only on an incremental improvement.
    prior = sum(counts[c]["previous"] for c in CONDS[-2:])
    return dict(counts=counts, failures=failures, advance=not failures and prior > 0,
                scope="archived transfer screen", worker=WORKER)


def worker(gpu):
    if sys.platform != "linux" or HERE != BASE / "gateH_late_20261214" or gpu not in range(4):
        raise RuntimeError("Requires an authorized idle GPU on 196")
    from PIL import Image
    import fcntl
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(G))
    import run
    run.inspect()
    import probe
    run.pin(Path(probe.__file__), "0185722e0c9deb834f1cfc0645d02dcfabf29007512543f005cc5783c9b9e73f")
    plan = list(sources())
    target = HERE / "screen" / WORKER[:16]
    target.mkdir(parents=True, exist_ok=True)
    lock = (target / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    paths = [target / f"{m['uid']}.json" for _, m, _, _ in plan]
    todo = [(args, out) for args, out in zip(plan, paths) if not out.exists()]
    if todo:
        core, c1 = run.bind(gpu)
        _, _, _, q = c1.load_frozen_manifest_and_projs()
        channel = c1.make_channel_c1("tripwire_full_sscd_128")
        ms = c1.ModelSuite(load_dinov2=True, load_lpips=False)
        for (name, m, cut, data), out in todo:
            slot = m["slot"]
            root = G / name / m["code"][:16] / str(slot)
            c1.OUT_C1 = root
            kid = f"draft_four_{slot}"
            run.pin(c1.key_file_path(kid), m["key"])
            key = c1.load_existing_key(kid)
            profiles = {}
            for c in CONDS:
                item = data[c]
                row = item["row"]
                if not row["raw"]["accept"]:
                    continue
                path = root / ("full_"+c+".png")
                run.pin(path, item["png"])
                with Image.open(path) as src:
                    image = src.convert("RGB")
                run.check(sha256(image.tobytes()).hexdigest() == row["rgb"], "RGB drift")
                states = probe.trajectory(ms, [image])[0]
                feat = ms.encode_sscd([image])[0]
                v = core.verify_sample_blind(states[-1], key, channel, is_dct_carrier=False,
                        hash_mode="sscd", query_emb=feat, Q_proj=q, veto_before_ecc=False,
                        thresholds_primary={"cut": cut})
                run.check(not v["invalid_input"] and v["verdicts_primary"]["cut"] == "Watermarked"
                          and not row["pc"] and abs(v["score_primary_raw"]-row["raw"]["score"]) < 1e-6,
                          "Archived acceptance not reproduced")
                signs = v["sigma_hat"]
                template = channel.embed(v["index_hat"], key.k_prng, signs, signs, v["h_dec"])["z_wm"]
                z = np.stack([core.latent_to_dct(s).reshape(-1) for s in states])
                ref = core.latent_to_dct(template).reshape(-1)
                profile = probe.profile(z, ref)
                run.check(abs(late.measure(z[-2], z[-1], ref) - late.archived(profile)) < 1e-6,
                          "Inconsistent trajectory")
                profiles[c] = dict(png=item["png"], profile=profile)
            run.publish(out, dict(worker=WORKER, archive=name, id=m, profiles=profiles))
            print("Verified", m["uid"], flush=True)
    doc = reduce_panel([json.loads(path.read_bytes()) for path in paths])
    run.publish(target / "summary.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--gpu", type=int, choices=range(4), required=True)
    worker(cli.parse_args().gpu)
