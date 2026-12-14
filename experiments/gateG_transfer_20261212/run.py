"""One new key per paired release. All GPU work runs on idle permitted 196 cards."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from freeze import BASE, D, F, HERE, RAW, check, digest, load, pin

PLAN = "f35fbd87263abe3bd80c6d25c83c81d38ba7455d96e3381ededb07b98197efe7"
DESIGN = "e6d241dac70633da82093dbfaf9c6b75c19c4713a7cc9304d2eec739a500cba9"
ARM = "tripwire_appD_dinov2_128"
CAL = "58aa4fdce6416d7352633d1e93c968a6d8d2d914313c2971e51ebcece71e6eba"
PC = "0d8ce70903a43859d45ade0dfe71e51047fe915ce49a5a63c8898a5772477919"


def inspect():
    check(sys.platform == "linux" and HERE == BASE / "gateG_transfer_20261212", "196 only")
    pin(HERE / "README.md", DESIGN)
    plan = load(HERE / "plan.json", PLAN)
    pin(HERE / "freeze.py", plan["code_sha"])
    pin(F / "carrier_only.py", "42ccee4f879848ea8ae170f216fc3160c3a95dd9ce6e2a35a717bd2c8c911bcf")
    pin(F / "panel.py", "f8e715ffc14d986f867245fabc755dbf7852ae4d6d9cfc58c054796f269a2b99")
    pin(D / "smoke.py", "cbd4cc63fb81037965387003a2d9979fcaf1d651d20a94030b02ae414b17912e")
    pin(D / "manifest.py", "1b8a691f1ca0f557820ba94f4902c74fdaa0283c22e50ae7acbef5bd7357b406")
    pin(D / "gatec_compat/stageC2_pgd_pc.py",
        "039961f7a0224fcdcafda1dd871bc33291fbd91c67ea79174a83d303031cf32a")
    sys.path[:0] = [str(F), str(D), str(D / "gatec_compat")]
    import panel
    import smoke
    panel.params()
    check(smoke.IMAGES == RAW / "val2017" and smoke.ARMS[1] == ARM, "Wrong Gate D assets")
    cal = load(D / "frozen/cal64_frozen_thresholds.json", CAL)
    pc = load(D / "frozen/pc_disjoint_cal100.json", PC)
    return plan, cal["operating_points"]["plain_ddim50"][ARM]["matched92"]["threshold"], pc


def bind(slot):
    import schedule
    import probe as p
    os.environ.update(CUDA_VISIBLE_DEVICES=schedule.ALL[slot], HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HOME="/data/liyanlei/huggingface")
    pin(D / "gatec_compat/gateC_core.py",
        "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a")
    import gateC_core
    gateC_core.SERVER196_AUTHORIZED_UUIDS = schedule.ALL.copy()
    p.SLOTS = schedule.ALL.copy()
    return p.bind(slot)


def publish(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        check(json.loads(path.read_bytes()) == doc, f"Existing record differs {path.name}")
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    os.link(tmp, path)
    tmp.unlink()


def setup(c1, root, bid, source):
    import smoke
    c1.OUT_C1 = root
    c1.MANIFEST_PATH, c1.PROTO_PATH = root / "manifest.json", root / "protocol.json"
    c1.IMPRINT_ALL_POS, c1.IMPRINT_BLOCKS = [0], (bid,)
    c1.COVERS_DIR = smoke.IMAGES
    # The archived loader always opens a cross-cover. Only the sibling stratum is requested.
    dm = load(D / "frozen_manifest.json", "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98")
    unused = dm["cohorts"]["dev8_covers"][0]
    pin(c1.COVERS_DIR / unused["file_name"], unused["sha256"])
    cal = load(smoke.GATE_C / "stageC1_confirm100/cal50_frozen_thresholds.json", smoke.OLD_CAL)
    publish(c1.MANIFEST_PATH, {"splits": {"confirm100_blocks": [{"block_id": bid, "indices": [0]}]},
            "public_projections": {k: cal[k] for k in ("Q64_sha256", "Q128_sha256")}})
    publish(c1.PROTO_PATH, {"sources": [source], "cross_covers_200": [{"path": unused["file_name"]}]})
    aux = root / "tripwire_aux_fit/tripwire_appD_aux_fit.json"
    publish(aux, load(D / "frozen/tripwire_appD_aux_fit.json", smoke.OLD_AUX))
    cal_path = root / "cal50_frozen_thresholds.json"
    cal.update(manifest_sha256=digest(c1.MANIFEST_PATH), aux_fit_sha256=digest(aux))
    publish(cal_path, cal)
    publish(root / "confirm100/expected_imprint_cohort.json", {
        "manifest_sha256": digest(c1.MANIFEST_PATH), "cal_sha256": digest(cal_path),
        "force_nested": False, "arms": {ARM: {"pos_list": [0]}}})
    c1.validate_frozen_cal50(cal_path)
    return cal


def evaluate(ms, core, c1, key, channel, image, pj, th, pc, rule, seed):
    import probe as p
    import carrier_only
    import stageC2_pgd_pc as c2
    images = [image]
    bits = ms.encode_dinov2_128(images)[0]
    transformed = ms.encode_dinov2_128(c2.purify_batch_pc(ms, images, base_seed=seed))[0]
    drift = c2.pc_drift_dinov2(bits, transformed)["ham_bits"]
    flag = drift > pc["dinov2_128_ham_q99"]
    states = p.trajectory(ms, images)[0]
    check(np.isfinite(states).all(), "Inversion failed")
    result = core.verify_sample_blind(states[-1], key, channel, is_dct_carrier=False,
        hash_mode="dinov2_128", query_bits=bits, p_j=pj, veto_before_ecc=False,
        thresholds_primary={"matched92": th})
    check(not result["invalid_input"], "Invalid verification")
    raw = result["verdicts_primary"]["matched92"]
    eligible = bool(result["sign_detected"] and result["eligible_for_accept"])
    before = raw == "Watermarked"
    base = before and not flag
    check(not before or eligible, "Impossible positive")
    scores = {}
    profile = None
    if eligible:
        signs = result["sigma_hat"]
        rec = channel.embed(result["index_hat"], key.k_prng, signs, signs, result["h_dec"])
        freq = np.stack([core.latent_to_dct(x) for x in states])
        profile = p.profile(freq, core.latent_to_dct(rec["z_wm"]))
        for m, cfg in rule["readouts"].items():
            scores[m] = float(carrier_only.features(profile,m) @ np.array(cfg["coefficients"]))
    added = eligible and scores["two_state"] >= rule["readouts"]["two_state"]["target_min"]
    return dict(raw=raw, semantic=float(result["score_primary_raw"]) if eligible else None,
                pc_seed=seed, drift=drift, pc_flag=flag, eligible=eligible, profile=profile, scores=scores,
                pre_base=before, pre_new=before and added, base=base, new=base and added,
                base_alert=raw == "Forged" or (before and flag),
                new_alert=raw == "Forged" or (before and (flag or not added)))


def run(slot, cohort, index):
    import fcntl
    os.umask(0o077)
    plan, th, pc = inspect()
    check(index in range(len(plan["cohorts"][cohort])) and index % 4 == slot, "Bad assignment")
    bid = (5000 if cohort == "pilot" else 6000) + index
    source = plan["cohorts"][cohort][index]
    root = HERE / PLAN[:16] / cohort / str(index)
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    check(not (root / "result.json").exists(), "Already completed")
    core, c1 = bind(slot)
    import smoke
    import panel
    import stageC2_pgd_pc as c2
    import torch
    started = time.monotonic()
    cal = setup(c1, root, bid, source)
    _, _, _, q = c1.load_frozen_manifest_and_projs()
    _, _, pj = panel.params()
    key_name = f"confirm_block_{bid}"
    key_path = c1.key_file_path(key_name)
    check(key_path.is_file() or not (root / "identity.json").exists(), "Missing committed key")
    key = c1.get_or_create_key(key_name)
    identity = dict(cohort=cohort, index=index, bid=bid, uid=source["uid"], slot=slot, plan=PLAN, design=DESIGN,
                    key_sha=digest(key_path), rule=plan["rule"]["primary"], release_seed=2026120800+bid,
                    code=digest(Path(__file__)), threshold=th, pc_cut=pc["dinov2_128_ham_q99"])
    publish(root / "identity.json", identity)
    arm = root / f"confirm100/block_{bid}/arms" / ARM
    if not (root / "release.json").exists():
        smoke.prepare(c1, core, root, ARM, bid, [source], q, pj, cal, {}, evaluate=False)
        publish(root / "release.json", {"clean": digest(arm/"images/00.png"),
                                       "sibling": digest(arm.parent.parent/"siblings/00.png")})
    release = json.loads((root / "release.json").read_bytes())
    pin(arm / "images/00.png", release["clean"])
    pin(arm.parent.parent / "siblings/00.png", release["sibling"])
    gc.collect()
    torch.cuda.empty_cache()
    print("release ready", index, round(time.monotonic()-started,1), flush=True)
    c1.cmd_run_confirm_imprint([ARM], bs=1, blocks=[bid], strata=["sibling_imprint"])
    gc.collect()
    torch.cuda.empty_cache()
    print("Imprint ready", index, round(time.monotonic()-started,1), flush=True)
    folder = arm / "imprint_live/sibling_imprint"
    fid, = json.loads((folder / "imprint_fidelity.json").read_bytes())["rows"]
    check(fid["source_uid"] == source["uid"] and fid["pos"] == 0, "Fidelity record mismatch")
    for stat in ("lpips","psnr","post_loss"):
        check(all(math.isfinite(fid[f"{stat}_s{t}"]) for t in (150,151)), "Invalid fidelity")
    ms = c1.ModelSuite(load_dinov2=True, load_lpips=False)
    check(c2.inspect_purifier_metadata(ms) == pc["purifier_metadata"], "PC schedule mismatch")
    channel = c1.make_channel_c1(ARM)
    with Image.open(pin(arm / "images/00.png",release["clean"])) as src:
        clean = src.convert("RGB")
    entries = {"clean": clean}
    for c in panel.p.EDITS:
        entries[c] = c1.apply_distortion(clean, c, seed=700000+bid)
    for t in ("s150","s151"):
        with Image.open(pin(folder / f"00_{t}.png",fid["sha256_"+t])) as src:
            entries[t] = src.convert("RGB")
    rows = {}
    for j,(name, image) in enumerate(entries.items()):
        row = evaluate(ms, core, c1, key, channel, image, pj, th, pc, plan["rule"], 900000+20*bid+j)
        row["rgb"] = panel.p.sha256(image.tobytes()).hexdigest()
        rows[name] = row
    publish(root / "result.json", dict(identity=identity, release=release, fidelity=fid, rows=rows,
            seconds=time.monotonic()-started, peak_bytes=torch.cuda.max_memory_allocated()))
    print("COMPLETE", cohort, index, digest(root / "result.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, choices=range(4), required=True)
    parser.add_argument("--cohort", choices=("pilot","confirm"), required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    run(args.slot, args.cohort, args.index)
