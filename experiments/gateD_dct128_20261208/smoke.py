"""Run one published cross-cover Imprint chunk and one released-target budget per dev8 worker."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from manifest import digest, exclusions, verify_disjoint


ROOT = Path(__file__).resolve().parent
SERVER_ROOT = Path("/data/liyanlei/watermark2_exp/gateD")
IMAGES = Path("/data/liyanlei/genstego_sota_assets/datasets/coco2017/raw/val2017")
GATE_C = SERVER_ROOT.parent / "gateC"
ASSETS = SERVER_ROOT.parent / "gateC_assets"
ARMS = ("dct_tail_r24_2048_128", "tripwire_appD_dinov2_128")
SLOTS = ("GPU-71ab6141-d73f-bb46-c691-043588feffa4", "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
         "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de", "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745")
OLD_CAL = "379e86828b99c3d858b19699793530d5a8df530653b4d3b169853d2e3ffabc85"
OLD_PC = "efe475c84e466e708e669b30c0e91e7204cdf03225c5303fb891e5ec73d299c0"
OLD_AUX = "07dbfb46cded09a798acda7707952897426dd828698edb174714d56a952df727"


def load(path):
    return json.loads(path.read_bytes())


def pinned(path, sha):
    if digest(path) != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return load(path)


def configure(c1, work, frozen, bid):
    rows = frozen["cohorts"]["dev8"][bid * 4:(bid + 1) * 4]
    covers = frozen["cohorts"]["dev8_covers"][bid * 4:(bid + 1) * 4]
    for row in (*rows, *covers):
        if digest(IMAGES / row["file_name"]) != row["sha256"]:
            raise ValueError(f"Dev image changed: {row['file_name']}")
    c1.OUT_C1 = work
    c1.MANIFEST_PATH = work / "manifest.json"
    c1.PROTO_PATH = work / "protocol.json"
    c1.COVERS_DIR = IMAGES
    c1.IMPRINT_ALL_POS = list(range(4))
    c1.HEADLINE_IMPRINT_ARMS = set(ARMS)
    stock = GATE_C / "stageC1_confirm100"
    old_cal = pinned(stock / "cal50_frozen_thresholds.json", OLD_CAL)
    old_pc = pinned(GATE_C / "stageC2_pgd_pc/pc_disjoint_cal100.json", OLD_PC)
    aux = pinned(stock / "tripwire_aux_fit/tripwire_appD_aux_fit.json", OLD_AUX)
    c1.atomic_write_json(c1.MANIFEST_PATH, {
        "splits": {"confirm100_blocks": [{"block_id": bid, "indices": list(range(4))}]},
        "public_projections": {name: old_cal[name] for name in ("Q64_sha256", "Q128_sha256")},
    })
    c1.atomic_write_json(c1.PROTO_PATH, {
        "sources": rows, "cross_covers_200": [{"path": row["file_name"]} for row in covers],
    })
    aux_path = work / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
    aux_path.parent.mkdir()
    c1.atomic_write_json(aux_path, aux)
    cal_path = work / "cal50_frozen_thresholds.json"
    prov = {"manifest_sha256": digest(c1.MANIFEST_PATH)}
    c1.atomic_write_json(cal_path, {**old_cal, **prov, "aux_fit_sha256": digest(aux_path)})
    prov["cal_sha256"] = digest(cal_path)
    (work / "confirm100").mkdir()
    c1.atomic_write_json(work / "confirm100/expected_imprint_cohort.json", {
        **prov, "force_nested": False, "arms": {arm: {"pos_list": list(range(4))} for arm in ARMS},
    })
    return rows, covers, old_cal, old_pc, aux["p_j"], prov


def generate_releases(ms, core, spec, channel, gspp, rows, q, seed):
    import numpy as np

    layout = core.dct_to_latent if spec["is_dct"] else lambda w: w.reshape(4, 64, 64)
    rng = np.random.default_rng(seed)
    positions = range(len(rows))
    sw, sn, pay = (np.stack(seq) for seq in zip(*(gspp.encode_signs(i, rng) for i in positions)))
    reference = np.stack([layout(sw[i] * core.keyed_mag_streams(i, gspp.k_prng, d=16384)[0]) for i in positions])
    prompts = [r["prompt"] for r in rows]
    draft = ms.generate_native(prompts, reference.astype(np.float32), bs=4)
    h_true = (core.binarize_sscd(ms.encode_sscd(draft), q) if spec["is_dct"]
              else ms.encode_dinov2_128(draft, bs=4))
    embedded = [channel.embed(i, gspp.k_prng, sw[i], sn[i], h_true[i]) for i in positions]
    releases = ms.generate_native(prompts, np.stack([e["z_wm"] for e in embedded]), bs=4)
    return releases, sw, pay, h_true, [e["slot_sig"] for e in embedded], rng


def prepare(c1, core, work, arm, bid, rows, q, weights, cal, prov, *, evaluate=True):
    import numpy as np
    from PIL import Image

    ms = c1.ModelSuite(load_dinov2=arm == ARMS[1], load_lpips=False)
    gspp = c1.load_existing_key(f"confirm_block_{bid}")
    spec = c1.CORE_ARMS[arm]
    channel = c1.make_channel_c1(arm)
    releases, sw, pay, h_true, signs, rng = generate_releases(ms, core, spec, channel, gspp, rows, q, 2026120800 + bid)
    siblings = ms.generate_native([r["prompt"] for r in rows],
                                  rng.standard_normal((len(rows), 4, 64, 64)).astype(np.float32), bs=4)
    block = work / f"confirm100/block_{bid}"
    adir = block / "arms" / arm
    (block / "siblings").mkdir(parents=True)
    (adir / "images").mkdir(parents=True)
    (adir / "eval_core").mkdir()
    meta = []
    for i, row in enumerate(rows):
        png = adir / f"images/{i:02d}.png"
        releases[i].save(png)
        with Image.open(png) as image:
            releases[i] = image.convert("RGB")
        siblings[i].save(block / f"siblings/{i:02d}.png")
        meta.append({"pos": i, "source_uid": row["uid"], "dataset": "COCO",
                     "png_sha256": digest(png), "slot_sig": signs[i]})
    c1.atomic_write_json(adir / "prep_meta.json", {"rows": meta})
    emb = ms.encode_sscd(releases)
    bits = None if spec["is_dct"] else ms.encode_dinov2_128(releases, bs=4)
    prep, rel = {"sw": sw, "pay": pay}, {"emb_rel": emb, "h_true": h_true}
    np.savez_compressed(block / "block_prep.npz", **prep)
    np.savez_compressed(adir / "rel_features.npz", **rel)
    if not evaluate:
        return adir, None
    plain = ms.invert_plain_ddim(releases, bs=4)
    np.save(adir / "eval_core/z_hat_clean_plain.npy", plain)
    vae, _ = ms.invert_vae100_ddim(releases, bs=2)
    clean = {}
    for track, z in (("plain_ddim50", plain), ("vae100_ddim50", vae)):
        result = c1.eval_block_condition(arm, bid, "clean", track, z, emb, bits, gspp, channel,
                                         q if spec["is_dct"] else None, weights, dict(enumerate(emb)),
                                         *c1.extract_frozen_thresholds(cal, arm, track), prep, rel, meta,
                                         provenance_digests=prov)
        c1.atomic_write_json(adir / "eval_core" / f"clean__{track}.json", result)
        clean[track] = sum(r["verdicts_primary"]["t94"] == "Watermarked" for r in result["rows"])
    return adir, clean


def pc_smoke(c1, c2, core, arm, bid, adir, rows, cal, pc, q, weights, provenance):
    import math

    ms = c1.ModelSuite(load_dinov2=arm == ARMS[1], load_lpips=False)
    if c2.inspect_purifier_metadata(ms) != pc["purifier_metadata"]:
        raise ValueError("Smoke purifier differs from pinned Gate C schedule")
    gspp = c1.load_existing_key(f"confirm_block_{bid}")
    ch = c1.make_channel_c1(arm)
    spatial = arm == ARMS[1]
    encode = ms.encode_dinov2_128 if spatial else ms.encode_sscd
    drift = c2.pc_drift_dinov2 if spatial else lambda a, b: c2.pc_drift_sscd(a, b, q)
    tau = pc["dinov2_128_ham_q99" if spatial else "sscd_q128_ham_q99"]
    thp, ths, _ = c1.extract_frozen_thresholds(cal, arm, "plain_ddim50")
    attack = c2.run_pgd_dinov2_whitebox if spatial else lambda m, im, target, ep: c2.run_pgd_sscd_whitebox(m, im, target, q, ep)
    meta = load(adir / "prep_meta.json")["rows"]
    imprint = adir / "imprint_live/cross_imprint"
    fid = load(imprint / "imprint_fidelity.json")["rows"]
    adv_dir = adir / "pgd_eps_2"
    adv_dir.mkdir()
    identities = [{"block_id": bid, "pos": i, "source_uid": r["uid"], "dataset": "COCO"} for i, r in enumerate(rows)]
    clean = [c2.open_verified_rgb(adir / f"images/{i:02d}.png", meta[i]["png_sha256"]) for i in range(4)]
    releases = encode(clean)
    targets = releases if spatial else core.binarize_sscd(releases, q)
    forged = []
    budgets = []
    for i, target in enumerate(targets):
        source = c2.open_verified_rgb(imprint / f"{i:02d}_s150.png", fid[i]["sha256_s150"])
        result = attack(ms, source, target, 2)
        result, linf, _ = c2.publish_adversarial(adv_dir / f"{i:02d}.png", result, source, 2, {
            **provenance, **identities[i], "released_sha256": meta[i]["png_sha256"],
            "imprint_sha256": fid[i]["sha256_s150"], "target_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
        }, c1.atomic_write_json)
        forged.append(result)
        budgets.append(linf)

    def panel(images, seed):
        purified = c2.purify_batch_pc(ms, images, base_seed=seed, bs=4)
        raw, pur = encode(images), encode(purified)
        inv = ms.invert_plain_ddim(images, bs=4)
        output = []
        for identity, z, a, b in zip(identities, inv, raw, pur):
            delta = drift(a, b)
            if not all(math.isfinite(v) for v in delta.values()):
                raise ValueError("Nonfinite PC drift")
            output.append(c2.pc_row(identity, delta, tau, pc["sscd_cos_drift_q99"], lambda: core.verify_sample_blind(
                z, gspp, ch, is_dct_carrier=not spatial, hash_mode="dinov2_128" if spatial else "sscd",
                query_emb=None if spatial else a, query_bits=a if spatial else None,
                Q_proj=None if spatial else q, p_j=weights if spatial else None, veto_before_ecc=not spatial,
                thresholds_primary=thp, thresholds_sym=ths,
            )))
        if len(output) != 4 or any(r["error"] for r in output):
            raise ValueError(f"Invalid verifier rows: {output}")
        return c2.pc_accounting(output)

    return {"pgd_eps_2": panel(forged, 92200), "max_linf_255": max(budgets),
            "genuine": {cond: panel(clean if cond == "clean" else [c1.apply_distortion(im, cond, seed=70100 + i)
                                                                    for i, im in enumerate(clean)], 91000 + j * 1000)
                        for j, cond in enumerate(c2.PC_CONDITIONS)}}


def worker(slot, frozen, manifest_sha):
    from gateC_core import bind_authorized_gpu
    import gateC_core as core

    print("BOUND", bind_authorized_gpu(slot, host="196"), flush=True)
    import numpy as np
    import torch
    import stageC1_confirm100_runner as c1
    import stageC2_pgd_pc as c2

    start = time.monotonic()
    bid, arm_index = divmod(slot, 2)
    arm = ARMS[arm_index]
    work = ROOT / "dev8" / f"gpu{slot}"
    work.mkdir()
    rows, covers, cal, pc, weights, prov = configure(c1, work, frozen, bid)
    _, _, _, q = c1.load_frozen_manifest_and_projs()
    keys = work / "keys"
    keys.mkdir()
    name = f"confirm_block_{bid}.pkl"
    key = ROOT / "private_keys" / f"dev8_{bid}.pkl"
    (keys / name).symlink_to(key)
    prov.update(gate_d_manifest_sha256=manifest_sha, key_sha256=digest(key))
    weights = np.asarray(weights, dtype=np.float64)
    dest, clean = prepare(c1, core, work, arm, bid, rows, q, weights, cal, prov)
    t_prep = time.monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    c1.cmd_run_confirm_imprint([arm], bs=4, blocks=[bid], strata=["cross_imprint"])
    t_imprint = time.monotonic()
    gc.collect()
    torch.cuda.empty_cache()
    pc_results = pc_smoke(c1, c2, core, arm, bid, dest, rows, cal, pc, q, weights, prov)
    end = time.monotonic()
    report = {"status": "DEV8_PASSED", "gpu_slot": slot, "uuid": SLOTS[slot], "arm": arm, "block": bid,
              "manifest_sha256": manifest_sha, "smoke_threshold_source": "Gate C frozen cal50 and PC anchors",
              "core_clean_accepts_out_of_4": clean, "imprint_trajectories": 4, "pgd_trajectories": 4,
              "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
              "seconds": {"prepare_and_verify": t_prep-start, "imprint": t_imprint-t_prep,
                          "pgd_and_pc": end-t_imprint, "total": end-start}, **pc_results}
    c1.atomic_write_json(work / "DEV8_DONE.json", report)
    print("DEV8_PASSED", slot, report["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--gpu-slot", type=int, choices=range(4))
    parser.add_argument("--setup", action="store_true")
    args = parser.parse_args()
    if (ROOT != SERVER_ROOT or args.setup == (args.gpu_slot is not None)
            or os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1"):
        parser.error("Requires the server 196 Gate D directory, offline flags, and exactly one dev8 mode")
    frozen = pinned(ROOT / "frozen_manifest.json", args.manifest_sha)
    protocol = pinned(ASSETS / "protocol/protocol.json", frozen["inputs_sha256"]["protocol"])
    gate_c = pinned(ASSETS / "protocol/gateC_manifest_v1.json", frozen["inputs_sha256"]["gate_c"])
    verify_disjoint(frozen["cohorts"], *exclusions(gate_c, protocol))
    sys.path.insert(0, str(ROOT / "gatec_compat"))
    if args.setup:
        from gateC_core import BlindGSPP

        keys = ROOT / "private_keys"
        keys.mkdir(mode=0o700)
        (ROOT / "dev8").mkdir()
        for name in ("dev8_0", "dev8_1", *(f"confirm128_{i}" for i in range(8))):
            path = keys / f"{name}.pkl"
            BlindGSPP.keygen_fresh(key_id=name).save(path)
            path.chmod(0o600)
        pins = {str(i): digest(keys / f"confirm128_{i}.pkl") for i in range(8)}
        if len(set(pins.values())) != 8:
            raise ValueError("Confirmation keys are not unique")
        (ROOT / "confirm_key_digests.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
        print("Frozen eight independent confirmation key digests and two dev keys", flush=True)
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != SLOTS[args.gpu_slot]:
            parser.error("Worker must start with the exact pinned UUID in CUDA_VISIBLE_DEVICES")
        worker(args.gpu_slot, frozen, args.manifest_sha)


if __name__ == "__main__":
    main()
