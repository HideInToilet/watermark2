"""Measure disjoint Gate D calibration on four UUID-bound workers and freeze feasible points."""

import argparse
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from protocol import ARMS, TRACKS, absolute_clean_points, read, validate_calibration
from smoke import GATE_C, OLD_AUX, OLD_CAL, ROOT, SERVER_ROOT, SLOTS, digest, generate_releases, pinned


MANIFEST_SHA = "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98"
CAL = ROOT / "calibration"
AUX_ANCHOR = GATE_C / "stageC1_confirm100/tripwire_aux_fit/tripwire_appD_aux_fit.json"
DRIFTS = ("sscd_cos_drift", "sscd_q64_ham", "sscd_q128_ham", "dinov2_128_ham")


def part(slot):
    half, arm = divmod(slot, 2)
    return ARMS[arm], slice(32 * half, 32 * (half + 1)), slice(25 * slot, 25 * (slot + 1))


def clean_panel(c1, c2, core, ms, arm, key, rows, q, weights, seed):
    spec, channel = c1.CORE_ARMS[arm], c1.make_channel_c1(arm)
    releases, *_ = generate_releases(ms, core, spec, channel, key, rows, q, seed)
    purified = c2.purify_batch_pc(ms, releases, base_seed=99064 + 32 * (seed - 2026120864))
    spatial = arm == ARMS[1]
    encode = ms.encode_dinov2_128 if spatial else ms.encode_sscd
    before, after = encode(releases), encode(purified)
    drifts = [c2.pc_drift_dinov2(a, b) if spatial else c2.pc_drift_sscd(a, b, q) for a, b in zip(before, after)]
    scores = {}
    for track in TRACKS:
        inversions = ms.invert_plain_ddim(releases, bs=4) if track == TRACKS[0] else ms.invert_vae100_ddim(releases)[0]
        c2.require_same_length(len(rows), before, after, drifts, inversions)
        scores[track] = []
        for latent, feature in zip(inversions, before):
            v = core.verify_sample_blind(latent, key, channel, is_dct_carrier=spec["is_dct"],
                                         hash_mode=spec["hash_mode"], query_bits=feature if spatial else None,
                                         query_emb=None if spatial else feature, Q_proj=None if spatial else q,
                                         p_j=weights if spatial else None, veto_before_ecc=spec["veto_before_ecc"])
            if v["invalid_input"]:
                raise ValueError("Nonfinite calibration inversion")
            score = v["score_primary_eff"]
            scores[track].append(score if math.isfinite(score) else None)
    return drifts, scores


def worker(slot, cohorts, core, c1, c2, q64, q128, weights):
    arm, cal, aux = part(slot)
    ms = c1.ModelSuite(load_dinov2=True)
    schedule = c2.inspect_purifier_metadata(ms)
    rows = cohorts["aux_pc_100"][aux]
    rng = np.random.default_rng(2026120899)
    latents = rng.standard_normal((100, 4, 64, 64)).astype(np.float32)[aux]
    images = ms.generate_native([r["prompt"] for r in rows], latents, bs=10)
    purified = c2.purify_batch_pc(ms, images, base_seed=99000 + aux.start)
    emb, pur = ms.encode_sscd(images), ms.encode_sscd(purified)
    dino, dino_pur = ms.encode_dinov2_128(images), ms.encode_dinov2_128(purified)
    c2.require_same_length(len(rows), emb, pur, dino, dino_pur)
    aux_drifts = []
    for a, b, c, d in zip(emb, pur, dino, dino_pur):
        d64, d128 = c2.pc_drift_sscd(a, b, q64), c2.pc_drift_sscd(a, b, q128)
        aux_drifts.append([d64["cos_drift"], d64["ham_bits"], d128["ham_bits"], c2.pc_drift_dinov2(c, d)["ham_bits"]])
    print(f"GPU {slot} completed {len(rows)} auxiliary PC images", flush=True)
    key = core.BlindGSPP.load(CAL / f"cal_key_{slot // 2}.pkl", use_fast_gf2=True)
    clean_rows = cohorts["cal64"][cal]
    drift, scores = clean_panel(c1, c2, core, ms, arm, key, clean_rows, q128, weights, 2026120864 + slot // 2)
    c1.atomic_write_json(CAL / f"gpu{slot}.json", {
        "slot": slot, "arm": arm, "manifest_sha256": MANIFEST_SHA, "purifier_metadata": schedule,
        "aux_uid": [r["uid"] for r in rows], "aux_drifts": aux_drifts,
        "cal_uid": [r["uid"] for r in clean_rows], "clean_drifts": drift, "scores": scores,
    })
    print(f"GPU {slot} completed {len(clean_rows)} clean images on both tracks", flush=True)


def pc_flag(arm, drift, pc):
    if not all(math.isfinite(x) for x in drift.values()):
        raise ValueError("Nonfinite PC drift")
    if arm == ARMS[1]:
        return drift["ham_bits"] > pc["dinov2_128_ham_q99"]
    return (drift["ham_bits"] > pc["sscd_q128_ham_q99"]
            or drift["cos_drift"] > pc["sscd_cos_drift_q99"])


def freeze(shards, cohorts):
    clean, aux = {a: {t: [] for t in TRACKS} for a in ARMS}, []
    pc = {"n_disjoint_clean": 100, "manifest_sha256": MANIFEST_SHA,
          "purifier_metadata": shards[0]["purifier_metadata"]}
    for slot, doc in enumerate(shards):
        arm, cal_rows, aux_rows = part(slot)
        expected = lambda name, idx: [r["uid"] for r in cohorts[name][idx]]
        if (type(doc["slot"]) is not int or doc["slot"] != slot or doc["arm"] != arm
                or doc["manifest_sha256"] != MANIFEST_SHA or doc["purifier_metadata"] != pc["purifier_metadata"]
                or doc["aux_uid"] != expected("aux_pc_100", aux_rows) or doc["cal_uid"] != expected("cal64", cal_rows)
                or any(type(uid) is not int for uid in doc["aux_uid"] + doc["cal_uid"])
                or len(doc["aux_drifts"]) != 25 or len(doc["clean_drifts"]) != 32
                or any(len(doc["scores"][track]) != 32 for track in TRACKS)):
            raise ValueError(f"Invalid calibration shard {slot}")
        aux.extend(doc["aux_drifts"])
    samples = np.asarray(aux, dtype=float)
    if samples.shape != (100, len(DRIFTS)) or not np.isfinite(samples).all():
        raise ValueError("Invalid auxiliary PC drift matrix")
    pc.update({f"{field}_q99": float(v) for field, v in zip(DRIFTS, np.quantile(samples, .99, axis=0))})
    for doc in shards:
        arm = doc["arm"]
        flags = [pc_flag(arm, drift, pc) for drift in doc["clean_drifts"]]
        for track in TRACKS:
            clean[arm][track].extend(None if flag else score for flag, score in zip(flags, doc["scores"][track]))
    operating, diagnostics, details = {}, [], {}
    for track in TRACKS:
        scores = {arm: clean[arm][track] for arm in ARMS}
        counts = {arm: {sum(s is not None and s >= cutoff for s in seq) for cutoff in seq if cutoff is not None}
                  for arm, seq in scores.items()}
        common = sorted(set.intersection(*counts.values()) & set(range(59, 65)))
        details[track] = {"eligible": {arm: sum(s is not None for s in seq) for arm, seq in scores.items()},
                          "matched_attainable_at_least_59": common,
                          "94_attainable": {arm: sorted(i for i in values if i >= 61) for arm, values in counts.items()}}
        try:
            operating[track] = absolute_clean_points(scores)
        except ValueError as exc:
            diagnostics.append(f"{track}: {exc}")
    return pc, {"manifest_sha256": MANIFEST_SHA, "operating_points": operating,
                "feasibility": details, "diagnostics": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("setup", "worker", "freeze"))
    parser.add_argument("--gpu-slot", type=int, choices=range(4))
    args = parser.parse_args()
    if ROOT != SERVER_ROOT or any(os.environ.get(k) != "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")):
        parser.error("Requires offline execution in the Gate D directory on server 196")
    if args.stage == "worker":
        if args.gpu_slot is None or os.environ.get("CUDA_VISIBLE_DEVICES") != SLOTS[args.gpu_slot]:
            parser.error("Worker requires its exact physical GPU UUID")
    elif args.gpu_slot is not None or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("Calibration setup and freeze require CPU-only execution")
    cohorts = pinned(ROOT / "frozen_manifest.json", MANIFEST_SHA)["cohorts"]
    sys.path.insert(0, str(ROOT / "gatec_compat"))
    import gateC_core as core
    if args.stage == "setup":
        CAL.mkdir(mode=0o700)
        for i in range(2):
            path = CAL / f"cal_key_{i}.pkl"
            core.BlindGSPP.keygen_fresh(key_id=f"gated_cal64_{i}").save(path)
            path.chmod(0o600)
        return 0
    if args.stage == "worker":
        print("BOUND", core.bind_authorized_gpu(args.gpu_slot, host="196"), flush=True)
    import stageC1_confirm100_runner as c1
    if args.stage == "worker":
        import stageC2_pgd_pc as c2
        aux = pinned(AUX_ANCHOR, OLD_AUX)
        old = pinned(GATE_C / "stageC1_confirm100/cal50_frozen_thresholds.json", OLD_CAL)
        with np.load(c1.PROJ_PATH) as source:
            q64, q128 = (np.ascontiguousarray(source[name], dtype=np.float64) for name in ("Q64", "Q128"))
        if any(c1.sha256_bytes(q.tobytes()) != old[f"{name}_sha256"] for name, q in (("Q64", q64), ("Q128", q128))):
            raise ValueError("Unpinned projection")
        worker(args.gpu_slot, cohorts, core, c1, c2, q64, q128, np.asarray(aux["p_j"], dtype=np.float64))
        return 0
    pc, cal = freeze([read(CAL / f"gpu{i}.json") for i in range(4)], cohorts)
    cal.update(aux_fit_sha256=OLD_AUX, key_sha256=[digest(CAL / f"cal_key_{i}.pkl") for i in range(2)])
    c1.atomic_write_json(CAL / "diagnostics.json", {**cal, "pc": pc})
    if cal["diagnostics"]:
        print("CALIBRATION_INFEASIBLE", cal["feasibility"], cal["diagnostics"], flush=True)
        return 2
    validate_calibration(cal, MANIFEST_SHA)
    pinned(AUX_ANCHOR, OLD_AUX)
    staging, dest = ROOT / ".freeze-calibration", ROOT / "frozen"
    if dest.exists():
        raise FileExistsError(dest)
    staging.mkdir()
    shutil.copyfile(AUX_ANCHOR, staging / "tripwire_appD_aux_fit.json")
    c1.atomic_write_json(staging / "pc_disjoint_cal100.json", pc)
    cal["pc_sha256"] = digest(staging / "pc_disjoint_cal100.json")
    c1.atomic_write_json(staging / "cal64_frozen_thresholds.json", cal)
    staging.rename(dest)
    print("CALIBRATION_FROZEN", cal["feasibility"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
