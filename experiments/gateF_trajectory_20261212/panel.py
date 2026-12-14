"""Read-only evaluation of P1's paired SD 2.1 clean releases on 196."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import evaluate as e
from evaluate import require
import probe as p
import schedule
import supplement as s
import veto


PANEL = p.BASE / "p1_coco1k_quality/runs/f21a41e2a7ff/full"
SHARDS = ("fa285204551664c1eeef4faa24ab4cd142a1fd675f3d2c9271813d4491986e88",
          "eb89a074d3254a2e701c3cc00e2cadb0253da41118ade4823e55f11a193956f5")
FROZEN = "f1cd6942e1ecc8b35ea662410549ec20175310724941da0af067494ba71634a0"
HERE = Path(__file__).resolve().parent
ROOT = HERE / ("panel_" + p.digest(Path(__file__))[:16])


def inventory():
    done = p.read(p.pin(PANEL / "P1_COCO1K_DONE",
        "31ab1c17627fe985805794370e10fe63a19923adc430cbbcea56cbf3a7fd2cef"))
    run = p.read(p.pin(PANEL / "run.json", "3b31138d1a4ce6cbe4dcc22a04ac23caaab808d0cffb78b31f0710a9eda878ed"))
    rows = p.read(p.pin(PANEL / "manifest.json",
        "d23e21d3c01d7ca68a735efb6508e1cef42fcf1ecb7f60a24ede01a4238efeb4"))["coco"]["rows"]
    require(len(rows) == len({r["image_id"] for r in rows}) == 1000, "Invalid P1 manifest")
    key = PANEL / ".p1-key"
    require(not key.is_symlink() and key.stat().st_mode & 0o077 == 0 and key.stat().st_size == 32,
            "Invalid P1 key permissions")
    p.pin(key, run["key_sha256"])
    items = []
    for i, pin in enumerate(SHARDS):
        root = PANEL / f"gpu{i}"
        receipt = p.read(p.pin(root / "P1_SHARD_DONE", pin))
        require(receipt["run_sha256"] == done["run_sha256"], "P1 run mismatch")
        hashes = {d.name: [] for d in (root / "releases").iterdir()}
        for r in rows[i*500:(i+1)*500]:
            item = {}
            for a in hashes:
                path = root / "releases" / a / f"{r['image_id']:012d}.png"
                doc = p.read(path.with_suffix(".json"))
                meta = doc["identity"]
                require((meta["arm"], meta["run_sha256"], meta["sample_id"]) ==
                        (a, done["run_sha256"], r["sample_id"]), "Invalid P1 ledger")
                hashes[a].append(doc["sha256"])
                item[a] = path, doc["sha256"]
            items.append(item)
        require(sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() == receipt["release_sha256"],
                "P1 release checksum mismatch")
    return items, key, rows


def params():
    p.pin(Path(p.__file__), schedule.PIN)
    for name, digest in [
        ("veto.py", "4fe72c466fc7b39a5a645d2b21f4f66d0bc5cfd0cd0f0b4f2261caee8c59b951"),
        ("evaluate.py", "eab80b50a2f545c1b3fbaf602893a1b91e508cb12d661c2734f99aedfefe365e"),
        ("analytic.py", "796795aeed3ce0f39fca45715e4d855062d537a280fe9408ae08f75d48a7a50b"),
        ("supplement.py", "a40495060eb70e706cf55a048606d4bc660dd9eff84f088141a80abd00665fd2"),
        ("schedule.py", "f1290a1d349dbacad2583714824847f910a0efebb42f9ba28644d8bf423811ab")]:
        p.pin(HERE / name, digest)
    cal = p.read(p.pin(p.C / "cal50_frozen_thresholds.json",
        "379e86828b99c3d858b19699793530d5a8df530653b4d3b169853d2e3ffabc85"))
    aux = p.read(p.pin(p.D / "frozen/tripwire_appD_aux_fit.json", cal["aux_fit_sha256"]))
    threshold = cal["arms"][e.APPD]["plain_ddim50"]["primary_94"]
    require(threshold["realized_accepts"] == 47 and threshold["n_total"] == 50, "AppD cutoff")
    return p.read(p.pin(HERE / "frozen.json", FROZEN)), threshold["threshold"], np.array(aux["p_j"])


def appd(core, key, channel, states, bits, pj, cutoff):
    z = states[-1]
    verdict = core.verify_sample_blind(z, key, channel, is_dct_carrier=False,
        hash_mode="dinov2_128", query_bits=bits, p_j=pj, veto_before_ecc=False)
    require(not verdict["invalid_input"] and np.isfinite(states).all(), "Invalid inversion")
    ok = verdict["sign_detected"] and verdict["eligible_for_accept"]
    row = {"accepted": bool(ok and verdict["score_primary_raw"] >= cutoff), "eligible": bool(ok)}
    if ok:
        signs = verdict["sigma_hat"]
        rec = channel.embed(verdict["index_hat"], key.k_prng, signs, signs, verdict["h_dec"])
        freq = np.stack([core.latent_to_dct(x) for x in states])
        row["profile"] = p.profile(freq, core.latent_to_dct(rec["z_wm"]))
        row["semantic"] = float(verdict["score_primary_raw"])
    return row


def compact(feat):
    return dict(eligible=feat["eligible"], accepted=feat["accepted"],
                veto_stats=veto.stats(feat["profile"]) if feat["eligible"] else {})


def batches(slot):
    start = (slot % 2) * 500
    for k in range(start, start + 500, 8):
        yield k, min(start + 500, k + 8)


def worker(slot):
    os.umask(0o077)
    require(sys.platform == "linux" and HERE == p.BASE / "gateF_trajectory_20261212", "196 required")
    frozen, cutoff, pj = params()
    items, key_path, _ = inventory()
    os.environ["CUDA_VISIBLE_DEVICES"] = schedule.ALL[slot]
    sys.path.insert(0, str(p.D / "gatec_compat"))
    p.pin(p.D / "gatec_compat/gateC_core.py",
          "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a")
    import gateC_core
    gateC_core.SERVER196_AUTHORIZED_UUIDS = schedule.ALL.copy()
    p.SLOTS = schedule.ALL.copy()
    core, c1 = p.bind(slot)
    key = core.BlindGSPP.keygen_fresh("quality_panel_p1", secret_entropy=key_path.read_bytes())
    _, _, _, q = c1.load_frozen_manifest_and_projs()
    dct = slot < 2
    arm = p.ARM if dct else e.APPD
    channel = c1.make_channel_c1(arm)
    ms = c1.ModelSuite(load_dinov2=not dct, load_lpips=False)
    ROOT.mkdir(exist_ok=True)
    for first, stop in batches(slot):
        dest = ROOT / f"{slot}_{first}.json"
        rec = {"arm": arm, "slot": slot, "first": first, "frozen": FROZEN,
               "code": p.digest(Path(__file__)), "images": [x[arm][1] for x in items[first:stop]]}
        if dest.exists():
            old = p.read(dest)
            require(len(old.pop("rows")) == stop - first and old == rec, "Checkpoint mismatch")
            continue
        images = []
        for item in items[first:stop]:
            with Image.open(p.pin(*item[arm])) as im:
                require(im.mode == "RGB" and im.size == (512, 512), "PNG mismatch")
                images.append(im.copy())
        if dct:
            emb = ms.encode_sscd(images)
            path = p.trajectory(ms, images)
            feats = [p.features(core, channel, key, q, z, a) for z, a in zip(path, emb, strict=True)]
            rec["rows"] = [compact(dict(r, accepted=s.decisions(r, frozen))) for r in feats]
        else:
            bits = ms.encode_dinov2_128(images)
            z = p.trajectory(ms, images)
            rec["rows"] = [compact(appd(core, key, channel, t, b, pj, cutoff))
                           for t, b in zip(z, bits, strict=True)]
        tmp = dest.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(rec, f, allow_nan=False)
        os.link(tmp, dest)
        tmp.unlink()
        print(slot, stop, flush=True)
    print("COMPLETE", slot, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, choices=schedule.ALL, required=True)
    worker(parser.parse_args().slot)
