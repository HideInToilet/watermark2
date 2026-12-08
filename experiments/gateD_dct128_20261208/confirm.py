"""Run the sealed Gate D production assignment for one physical GPU."""

import argparse
import gc
import json
import os
import time

import numpy as np

from calibration import pc_flag
from protocol import ARMS, BLOCKS, BLOCKS_BY_GPU, BLOCK_SIZE, BUDGETS, ENDPOINTS, PC_CONDITIONS, POINTS, TRACKS, read, validate_id
from reconcile import CORE, IMPRINT, artifact_digests, load_release, verify_recovery
from smoke import ASSETS, GATE_C, IMAGES, OLD_CAL, ROOT, SERVER_ROOT, digest, pinned, prepare


def adapt(c1, work, cohorts, bids, aux_path, points, projections, reprompts, *, reuse=False):
    c1.OUT_C1 = work
    c1.MANIFEST_PATH = work / "manifest.json"
    c1.PROTO_PATH = work / "protocol.json"
    c1.COVERS_DIR = IMAGES
    c1.IMPRINT_ALL_POS = list(range(BLOCK_SIZE))
    c1.IMPRINT_BLOCKS = tuple(range(BLOCKS))
    c1.HEADLINE_IMPRINT_ARMS = set(ARMS)

    def publish(path, obj):
        if reuse:
            if path.read_bytes() != json.dumps(obj, indent=2).encode("utf-8"):
                raise ValueError(f"Banked adapter metadata differs: {path}")
        else:
            c1.atomic_write_json(path, obj)

    publish(c1.MANIFEST_PATH, {"public_projections": projections, "splits": {"confirm100_blocks": [
        {"block_id": bid, "indices": list(range(bid * BLOCK_SIZE, (bid + 1) * BLOCK_SIZE))} for bid in bids]}})
    publish(c1.PROTO_PATH, {"sources": cohorts["confirm128"], "reprompt_i2p_200": reprompts,
        "cross_covers_200": [{"path": r["file_name"]} for r in cohorts["confirm128_covers"]]})
    adapter_aux = work / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
    if reuse:
        if not adapter_aux.is_symlink() or adapter_aux.resolve(strict=True) != aux_path.resolve(strict=True):
            raise ValueError(f"Banked auxiliary anchor differs: {adapter_aux}")
    else:
        adapter_aux.parent.mkdir()
        adapter_aux.symlink_to(aux_path)
    adapter_cal = work / "cal50_frozen_thresholds.json"
    config = {a: {t: {"primary_94": {**points[t][a]["cal64_94"], "feasible": True},
                       "primary_90": {**points[t][a]["matched92"], "feasible": True},
                       "sym_94": {"feasible": False}, "sym_90": {"feasible": False}}
                  for t in TRACKS} for a in ARMS}
    binding = {"manifest_sha256": digest(c1.MANIFEST_PATH)}
    publish(adapter_cal, {**binding, **projections, "aux_fit_sha256": digest(aux_path), "arms": config})
    binding["cal_sha256"] = digest(adapter_cal)
    publish(work / "confirm100/expected_imprint_cohort.json", {
        **binding, "force_nested": False, "arms": {a: {"pos_list": list(range(BLOCK_SIZE))} for a in ARMS}})
    return binding


def resume_batches(slot):
    bids = BLOCKS_BY_GPU[slot]
    # Keep DCT's original two-block adapter files and ledger provenance byte-for-byte.
    for workspace in (slot - 2, slot):
        yield ARMS[0], workspace, tuple(bid for bid in bids if bid % 4 == workspace)
    yield ARMS[1], slot, bids


def validate_banked_core(c1, work, arm, bid, rows, binding, key_sha):
    block = work / f"confirm100/block_{bid}"
    adir = block / "arms" / arm
    core = adir / "eval_core"
    expected = {i: (row["uid"], row["dataset"]) for i, row in enumerate(rows)}
    meta = read(adir / "prep_meta.json")["rows"]
    if len(meta) != BLOCK_SIZE or len(expected) != BLOCK_SIZE:
        raise ValueError(f"Incomplete banked prep for block {bid}")
    releases = []
    for i, row in enumerate(meta):
        validate_id(row, bid, i, expected, has_block=False)
        sha = digest(adir / f"images/{i:02d}.png")
        if sha != row["png_sha256"]:
            raise ValueError(f"Banked release digest differs for block {bid}, position {i}")
        releases.append(sha)
    required = [block / "block_prep.npz", adir / "rel_features.npz", core / "z_hat_clean_plain.npy"]
    required.extend(block / f"siblings/{i:02d}.png" for i in range(BLOCK_SIZE))
    required.extend(core / f"condition_inputs/{condition}/{i:02d}.png"
                    for condition in CORE if condition != "clean" for i in range(BLOCK_SIZE))
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing banked core artifact: {path}")
    provenance = {**binding, "key_sha256": key_sha,
                  "arm_config_sha256": c1.sha256_bytes(json.dumps(c1.CORE_ARMS[arm], sort_keys=True).encode()),
                  "rel_images_sha256": c1.sha256_bytes("|".join(releases).encode())}
    for condition in CORE:
        for track in TRACKS:
            path = core / f"{condition}__{track}.json"
            ledger = read(path)
            if (ledger["provenance"] != provenance or ledger["arm"] != arm or ledger["condition"] != condition
                    or ledger["track"] != track or len(ledger["rows"]) != BLOCK_SIZE or ledger["n_rows"] != BLOCK_SIZE):
                raise ValueError(f"Banked core ledger does not match provenance: {path}")
            for i, row in enumerate(ledger["rows"]):
                validate_id(row, bid, i, expected)


def features(ms, c2, arm, images, q, seed):
    spatial = arm == ARMS[1]
    encode = ms.encode_dinov2_128 if spatial else ms.encode_sscd
    purified = c2.purify_batch_pc(ms, images, base_seed=seed)
    raw, transformed = encode(images), encode(purified)
    c2.require_same_length(len(images), raw, transformed)
    drift = [c2.pc_drift_dinov2(a, b) if spatial else c2.pc_drift_sscd(a, b, q) for a, b in zip(raw, transformed)]
    return raw, drift


def identities(arm, bid, rows, covers):
    return [{"arm": arm, "block_id": bid, "pos": i, "source_uid": r["uid"], "dataset": r["dataset"],
             "cover_uid": c["uid"]} for i, (r, c) in enumerate(zip(rows, covers))]


def outcomes(c2, paths, base, pc, arm, condition, before, drift):
    for track, file in zip(TRACKS, paths):
        ledger = read(file)
        c2.require_same_length(BLOCK_SIZE, before, drift, ledger["rows"])
        side = {"track": track, "condition": condition}
        for ident, r, d in zip(base, ledger["rows"], drift):
            if any(type(r[k]) is not type(ident[k]) or r[k] != ident[k] for k in ("block_id", "pos", "source_uid", "dataset")):
                raise ValueError(f"D1 identity mismatch in {file}")
            flag = pc_flag(arm, d, pc)
            for point, tag in zip(POINTS, ("t94", "t90")):
                verdict = r["verdicts_primary"][tag]
                if verdict not in c2.VERDICTS:
                    raise ValueError(f"Invalid verdict in {file}")
                accepted = verdict == "Watermarked"
                yield {**ident, **side, "point": point, "pre_pc_accept": accepted,
                       "post_pc_accept": accepted and not flag, "pc_flag": flag, "drift": d}


def d2(c1, c2, core, ms, arm, bid, adir, ids, clean, pc, q, weights, threshold, provenance):
    spatial = arm == ARMS[1]
    gspp = c1.load_existing_key(f"confirm_block_{bid}")
    ch = c1.make_channel_c1(arm)
    spec = c1.CORE_ARMS[arm]
    encode = ms.encode_dinov2_128 if spatial else ms.encode_sscd
    reference = encode(clean)
    targets = reference if spatial else core.binarize_sscd(reference, q)
    imp = adir / "imprint_live/cross_imprint"
    fid = read(imp / "imprint_fidelity.json")["rows"]
    releases = read(adir / "prep_meta.json")["rows"]
    c2.require_same_length(BLOCK_SIZE, ids, targets, releases, fid)
    sources = [c2.open_verified_rgb(imp / f"{i:02d}_s150.png", r["sha256_s150"]) for i, r in enumerate(fid)]
    source_features = encode(sources)
    source_bits = source_features if spatial else core.binarize_sscd(source_features, q)

    def panel(condition, imgs, seed):
        raw, drift = features(ms, c2, arm, imgs, q, seed)
        z = ms.invert_plain_ddim(imgs, bs=4)
        bits = raw if spatial else core.binarize_sscd(raw, q)
        c2.require_same_length(len(ids), raw, drift, z, bits)
        for idx, (identity, latent, feat, delta) in enumerate(zip(ids, z, raw, drift)):
            result = core.verify_sample_blind(latent, gspp, ch, is_dct_carrier=not spatial, hash_mode=spec["hash_mode"],
                query_emb=None if spatial else feat, query_bits=feat if spatial else None,
                Q_proj=None if spatial else q, p_j=weights if spatial else None,
                veto_before_ecc=spec["veto_before_ecc"], thresholds_primary={"t94": threshold})
            if result["invalid_input"]:
                raise ValueError("Invalid D2 inversion")
            accepted = c2.verifier_t94(result) == "Watermarked"
            flag = pc_flag(arm, delta, pc)
            row = {**identity, "condition": condition, "pre_pc_accept": accepted, "post_pc_accept": accepted and not flag,
                   "pc_flag": flag, "drift": delta, "sign_detected": result["sign_detected"],
                   "ecc_decoded": result["ecc_decoded"], "index_recovered": result["index_hat"] == idx}
            if condition.startswith("pgd_"):
                row.update(target_ham_before=int(np.count_nonzero(targets[idx] != source_bits[idx])),
                           target_ham_after=int(np.count_nonzero(targets[idx] != bits[idx])))
            yield row

    for eps in BUDGETS:
        adv_dir = adir / f"pgd_eps_{eps}"
        adv_dir.mkdir()
        images = []
        for i, (source, target, ident) in enumerate(zip(sources, targets, ids)):
            result = (c2.run_pgd_dinov2_whitebox(ms, source, target, eps) if spatial else
                      c2.run_pgd_sscd_whitebox(ms, source, target, q, eps))
            image, _, _ = c2.publish_adversarial(adv_dir / f"{i:02d}.png", result, source, eps, {
                **provenance, **ident, "eps_255": eps, "target_sha256": c1.sha256_bytes(target.tobytes()),
                "release_sha256": releases[i]["png_sha256"], "imprint_sha256": fid[i]["sha256_s150"],
            }, c1.atomic_write_json)
            images.append(image)
        yield from panel(f"pgd_{eps}", images, 92200 + bid * 100 + eps * 1000)
    for j, cond in enumerate(PC_CONDITIONS):
        images = clean if cond == "clean" else [c1.apply_distortion(im, cond, seed=70000 + bid * 100 + k)
                                                for k, im in enumerate(clean)]
        yield from panel(cond, images, 91000 + bid * 100 + j * 1000)


def run(slot, root, frozen, cal, pc, aux_path, key_pins, pins, release, recovery):
    from gateC_core import bind_authorized_gpu

    print("BOUND", bind_authorized_gpu(slot, host="196"), flush=True)
    import torch
    import gateC_core as core
    import stageC1_confirm100_runner as c1
    import stageC2_pgd_pc as c2
    from PIL import Image

    if not c1.SD15_HUB.is_dir():
        raise FileNotFoundError("SD 1.5 is required for both verification tracks")
    bids = BLOCKS_BY_GPU[slot]
    cohorts = frozen["cohorts"]
    old_cal = pinned(GATE_C / "stageC1_confirm100/cal50_frozen_thresholds.json", OLD_CAL)
    projections = {f"{name}_sha256": old_cal[f"{name}_sha256"] for name in ("Q64", "Q128")}
    reprompts = pinned(ASSETS / "protocol/protocol.json", frozen["inputs_sha256"]["protocol"])["reprompt_i2p_200"][:128]
    weights = np.asarray(read(aux_path)["p_j"], dtype=np.float64)
    points = cal["operating_points"]
    blocks = {b: {"rows": [], "pc_rows": [], "d1_other": [], "artifacts": {},
                  "provenance": {**pins, "key_sha256": key_pins[str(b)]}} for b in bids}
    for arm, owner, group_bids in resume_batches(slot):
        workspace = root / f"gpu{owner}" / arm
        reuse = arm == ARMS[0]
        if not reuse:
            workspace.mkdir()
        binding = adapt(c1, workspace, cohorts, group_bids, aux_path, points, projections, reprompts, reuse=reuse)
        _, _, _, q = c1.load_frozen_manifest_and_projs()
        for bid in group_bids:
            key = ROOT / "private_keys" / f"confirm128_{bid}.pkl"
            if digest(key) != key_pins[str(bid)]:
                raise ValueError(f"Wrong confirmation key {bid}")
            p = c1.key_file_path(f"confirm_block_{bid}")
            if reuse:
                if not p.is_symlink() or p.resolve(strict=True) != key:
                    raise ValueError(f"Banked key link differs for block {bid}")
            else:
                p.parent.mkdir(exist_ok=True)
                p.symlink_to(key)
            group = slice(bid * BLOCK_SIZE, (bid + 1) * BLOCK_SIZE)
            for cover in cohorts["confirm128_covers"][group]:
                if digest(IMAGES / cover["file_name"]) != cover["sha256"]:
                    raise ValueError("Cross-cover image changed")
            if reuse:
                validate_banked_core(c1, workspace, arm, bid, cohorts["confirm128"][group], binding, key_pins[str(bid)])
                print(f"GPU {slot} reused DCT core block {bid}: 16 releases, 17 Plain and 17 VAE100 ledgers", flush=True)
            else:
                prepare(c1, core, workspace, arm, bid, cohorts["confirm128"][group], q, weights, None, binding, evaluate=False)
        if not reuse:
            gc.collect()
            torch.cuda.empty_cache()
            c1.cmd_run_confirm_eval([arm], all_tracks=True)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"GPU {slot} entering Imprint {arm} blocks {group_bids}", flush=True)
        c1.cmd_run_confirm_imprint([arm], blocks=list(group_bids), verify_vae151=True)
        gc.collect()
        torch.cuda.empty_cache()
        ms = c1.ModelSuite(load_dinov2=arm == ARMS[1])
        if c2.inspect_purifier_metadata(ms) != pc["purifier_metadata"]:
            raise ValueError("Purifier schedule differs from frozen PC calibration")
        for bid in group_bids:
            group = slice(bid * BLOCK_SIZE, (bid + 1) * BLOCK_SIZE)
            ids = identities(arm, bid, cohorts["confirm128"][group], cohorts["confirm128_covers"][group])
            store = blocks[bid]
            adir = workspace / f"confirm100/block_{bid}/arms/{arm}"
            meta = read(adir / "prep_meta.json")["rows"]
            clean = [c2.open_verified_rgb(adir / f"images/{i:02d}.png", r["png_sha256"]) for i, r in enumerate(meta)]
            for j, condition in enumerate((*CORE, *IMPRINT)):
                if condition in CORE:
                    area = adir / "eval_core"
                    files = [area / f"condition_inputs/{condition}/{i:02d}.png" for i in range(BLOCK_SIZE)]
                else:
                    area = adir / "imprint_live"
                    stratum, tag = condition.rsplit("_", 1)
                    files = [area / f"{stratum}/{i:02d}_{tag}.png" for i in range(BLOCK_SIZE)]
                images = clean if condition == "clean" else []
                if condition != "clean":
                    for file in files:
                        with Image.open(file) as rgb:
                            images.append(rgb.convert("RGB"))
                raw, drift = features(ms, c2, arm, images, q, 132000 + bid * 100 + j * 1000)
                paths = [area / f"{condition}__{track}.json" for track in TRACKS]
                dst = store["rows"] if condition in ENDPOINTS else store["d1_other"]
                dst.extend(outcomes(c2, paths, ids, pc, arm, condition, raw, drift))
            threshold = points[TRACKS[0]][arm]["matched92"]["threshold"]
            store["pc_rows"].extend(d2(c1, c2, core, ms, arm, bid, adir, ids, clean, pc, q, weights, threshold, store["provenance"]))
            print(f"GPU {slot} completed {arm} block {bid} through D2", flush=True)
        del ms
        gc.collect()
        torch.cuda.empty_cache()
    ledgers = {}
    for bid, store in blocks.items():
        store["artifacts"] = artifact_digests(root, slot, bid)
        path = root / f"block_{bid}.json"
        c1.atomic_write_json(path, store)
        ledgers[str(bid)] = digest(path)
    c1.atomic_write_json(root / "logs" / f"GPU{slot}_ALL_DONE", {"gpu_slot": slot, "provenance": pins,
        "release_sha256": release, "recovery_sha256": recovery, "blocks": ledgers, "finished_unix": time.time()})


def main():
    from gateC_core import SERVER196_AUTHORIZED_UUIDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-slot", type=int, required=True, choices=BLOCKS_BY_GPU)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--recovery-sha256", required=True)
    args = parser.parse_args()
    if (ROOT != SERVER_ROOT or os.environ.get("CUDA_VISIBLE_DEVICES") != SERVER196_AUTHORIZED_UUIDS[args.gpu_slot]
            or any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        parser.error("Requires the exact physical GPU UUID and offline mode on server 196")
    frozen, cal, pc, aux, keys, pins = load_release(ROOT, args.release_sha256)
    verify_recovery(ROOT, args.release_sha256, args.recovery_sha256)
    run(args.gpu_slot, ROOT / "confirm128", frozen, cal, pc, aux, keys, pins, args.release_sha256, args.recovery_sha256)


if __name__ == "__main__":
    main()
