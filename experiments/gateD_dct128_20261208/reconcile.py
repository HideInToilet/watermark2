"""Verify the committed release, complete D1/D2 ledgers, and published Gate D sample digests."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from calibration import pc_flag
from protocol import (ARMS, BLOCKS, BLOCK_SIZE, BLOCKS_BY_GPU, BUDGETS, ENDPOINTS, PC_CONDITIONS, POINTS,
                      TRACKS, completion_markers, is_sha, read, reconcile, validate_calibration, validate_id)
from smoke import OLD_AUX, digest, pinned


CORE = ("clean", "jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2",
        "erasing25", "vae_rt", "regen_s06", "reprompt_sd21", "reprompt_sd15", "scrub_mag", "scrub_q25", "reflect05")
IMPRINT = tuple(f"{stratum}_s{step}" for stratum, step in product(("sibling_imprint", "cross_imprint"), (150, 151)))
ANCHORS = ("frozen_manifest.json", "confirm_key_digests.json", "preregistration.json", "frozen/cal64_frozen_thresholds.json",
           "frozen/pc_disjoint_cal100.json", "frozen/tripwire_appD_aux_fit.json")
CODE = ("manifest.py", "smoke.py", "calibration.py", "confirm.py", "protocol.py", "reconcile.py", "launch.py",
        "gatec_compat/gateC_core.py", "gatec_compat/stageC1_confirm100_runner.py", "gatec_compat/stageC2_pgd_pc.py",
        "gatec_compat/summarize_gateC.py")
FROZEN_RELEASE = "frozen/release.json"
RECOVERY_RECEIPT = "frozen/recovery.json"
RECOVERY_CODE = ("confirm.py", "protocol.py", "reconcile.py", "launch.py", "smoke.py", "calibration.py",
                 "gatec_compat/gateC_core.py")


def require(val, message):
    if not val:
        raise ValueError(message)


def load_release(local, release_sha):
    release = pinned(local / FROZEN_RELEASE, release_sha)
    files = release["files"]
    require(set(files) == set((*ANCHORS, *CODE)), "Frozen release inventory is incomplete")
    for name in files:
        original = local / "preregistered" / name
        path = original if name in RECOVERY_CODE and original.is_file() else local / name
        require(is_sha(files[name]) and digest(path) == files[name], f"Frozen release digest mismatch: {name}")
    frozen, keys, prereg, cal, pc, aux = [read(local / name) for name in ANCHORS]
    sha = files["frozen_manifest.json"]
    require(prereg["manifest_sha256"] == sha and pc["manifest_sha256"] == sha and pc["n_disjoint_clean"] == 100
            and cal["pc_sha256"] == files[ANCHORS[4]] and cal["aux_fit_sha256"] == OLD_AUX == files[ANCHORS[5]],
            "Frozen calibration custody mismatch")
    validate_calibration(cal, sha)
    require(cal["diagnostics"] == [] and len(aux["p_j"]) == 128, "Calibration errors or invalid Appendix D anchor")
    require(set(keys) == set(str(b) for group in BLOCKS_BY_GPU.values() for b in group)
            and all(is_sha(v) for v in keys.values()) and len(set(keys.values())) == 8, "Invalid confirmation key pins")
    return frozen, cal, pc, local / ANCHORS[-1], keys, {"manifest_sha256": sha, "calibration_sha256": files[ANCHORS[3]]}


def verify_recovery(local, original_sha, recovery_sha):
    receipt = pinned(local / RECOVERY_RECEIPT, recovery_sha)
    require(receipt["original_release_sha256"] == original_sha, "Recovery is not bound to the preregistered release")
    require(receipt["blocks_by_gpu"] == {str(s): list(b) for s, b in BLOCKS_BY_GPU.items()}, "Invalid recovery ownership")
    require(receipt["dct_workspace_by_block"] == {str(b): b % 4 for b in range(BLOCKS)},
            "Invalid banked DCT workspaces")
    files = receipt["files"]
    require(set(files) == set(RECOVERY_CODE), "Incomplete recovery code inventory")
    for name, wanted in files.items():
        require(is_sha(wanted) and digest(local / name) == wanted, f"Recovery code digest mismatch: {name}")


def paths_for_block(root, slot, bid):
    for arm in ARMS:
        workspace = bid % 4 if arm == ARMS[0] else slot
        folder = root / f"gpu{workspace}/{arm}/confirm100/block_{bid}"
        yield arm, folder, folder / "arms" / arm


def artifact_digests(root, slot, bid):
    """Require all scheduled artifacts and hash every published file in each arm/block."""
    artifacts = {}
    for arm, block, folder in paths_for_block(root, slot, bid):
        core = folder / "eval_core"
        imprint = folder / "imprint_live"
        expect = [block / "block_prep.npz", folder / "prep_meta.json", folder / "rel_features.npz",
                  core / "z_hat_clean_plain.npy"]
        expect.extend(core / f"{c}__{t}.json" for c, t in product(CORE, TRACKS))
        expect.extend(imprint / f"{c}__{t}.json" for c, t in product(IMPRINT, TRACKS))
        expect.extend(imprint / s / "imprint_fidelity.json" for s in ("sibling_imprint", "cross_imprint"))
        for i in range(BLOCK_SIZE):
            expect.extend((folder / f"images/{i:02d}.png", block / f"siblings/{i:02d}.png"))
            expect.extend(core / f"condition_inputs/{c}/{i:02d}.png" for c in CORE if c != "clean")
            expect.extend(imprint / f"{s}/{i:02d}_{tag}" for s, tag in product(
                ("sibling_imprint", "cross_imprint"), ("s150.png", "s151.png", "loss.json")))
            expect.extend(folder / f"pgd_eps_{eps}/{i:02d}.{ext}" for eps, ext in product(BUDGETS, ("png", "json")))
        for path in expect:
            require(path.is_file() and not path.is_symlink(), f"Missing regular artifact {path.relative_to(root)}")
        for path in sorted(block.rglob("*")):
            if path.is_file():
                require(not path.is_symlink() and not path.name.startswith("."), f"Unexpected staged artifact {path}")
                artifacts[path.relative_to(root).as_posix()] = digest(path)
    return artifacts


def verify_production_block(root, slot, bid, doc, frozen, pc):
    from PIL import Image, ImageChops

    artifacts = artifact_digests(root, slot, bid)
    require(doc["artifacts"] == artifacts, f"Artifact digest mismatch in block {bid}")
    cohort = slice(bid * BLOCK_SIZE, (bid + 1) * BLOCK_SIZE)
    expected = {i: (r["uid"], r["dataset"]) for i, r in enumerate(frozen["cohorts"]["confirm128"][cohort])}
    covers = [r["uid"] for r in frozen["cohorts"]["confirm128_covers"][cohort]]
    tracked = {}
    for condition_matrix, conditions in ((doc["rows"], ENDPOINTS), (doc["d1_other"], tuple(c for c in (*CORE, *IMPRINT) if c not in ENDPOINTS))):
        required = set(product(ARMS, TRACKS, POINTS, conditions, range(BLOCK_SIZE)))
        for row in condition_matrix:
            pos = row["pos"]
            validate_id(row, bid, pos, expected)
            key = row["arm"], row["track"], row["point"], row["condition"], pos
            require(key in required and all(type(row[k]) is bool for k in ("pre_pc_accept", "post_pc_accept", "pc_flag"))
                    and row["pc_flag"] == pc_flag(row["arm"], row["drift"], pc)
                    and row["post_pc_accept"] == (row["pre_pc_accept"] and not row["pc_flag"]), f"Invalid D1 outcome {key}")
            if row["condition"].startswith("cross_"):
                require(type(row["cover_uid"]) is int and row["cover_uid"] == covers[pos], f"Wrong cross-cover ID {key}")
            required.remove(key)
            tracked[key] = row
        require(not required, f"Incomplete D1 matrix in block {bid}")
    for row in doc["pc_rows"]:
        require(row["pc_flag"] == pc_flag(row["arm"], row["drift"], pc), "D2 PC alarm does not match frozen thresholds")
        if row["condition"].startswith("pgd_"):
            for field in ("target_ham_before", "target_ham_after"):
                require(type(row[field]) is int and 0 <= row[field] <= 128, "Invalid target Hamming distance")
    for arm, _, folder in paths_for_block(root, slot, bid):
        meta = read(folder / "prep_meta.json")["rows"]
        require(len(meta) == BLOCK_SIZE, "Incomplete release metadata")
        for i, r in enumerate(meta):
            validate_id(r, bid, i, expected, has_block=False)
            require(digest(folder / f"images/{i:02d}.png") == r["png_sha256"], f"Release digest mismatch {bid}/{i}")
        for stratum in ("sibling_imprint", "cross_imprint"):
            sub = folder / "imprint_live" / stratum
            fid = read(sub / "imprint_fidelity.json")
            require(fid["arm"] == arm and type(fid["block_id"]) is int and fid["block_id"] == bid
                    and fid["stratum"] == stratum and len(fid["rows"]) == BLOCK_SIZE, "Invalid fidelity ledger")
            for i, r in enumerate(fid["rows"]):
                validate_id(r, bid, i, expected, has_block=False)
                loss = read(sub / f"{i:02d}_loss.json")
                require(type(loss["source_uid"]) is int and loss["source_uid"] == expected[i][0], "Wrong loss lineage")
                for tag in ("s150", "s151"):
                    require(digest(sub / f"{i:02d}_{tag}.png") == r[f"sha256_{tag}"] == loss[f"sha256_{tag}"],
                            "Imprint checkpoint digest mismatch")
        for condition, track in product((*CORE, *IMPRINT), TRACKS):
            area = "eval_core" if condition in CORE else "imprint_live"
            ledger = read(folder / area / f"{condition}__{track}.json")
            require(ledger["arm"] == arm and ledger["condition"] == condition and ledger["track"] == track
                    and len(ledger["rows"]) == BLOCK_SIZE, "Invalid D1 verification ledger")
            for i, row in enumerate(ledger["rows"]):
                validate_id(row, bid, i, expected)
                for point, tag in zip(POINTS, ("t94", "t90")):
                    verdict = row["verdicts_primary"][tag]
                    require(verdict in ("Watermarked", "Forged", "Unverified", "Unwatermarked")
                            and (verdict == "Watermarked") == tracked[arm, track, point, condition, i]["pre_pc_accept"],
                            "D1 pre-PC verdict mismatch")
        for eps, i in product(BUDGETS, range(BLOCK_SIZE)):
            png = folder / f"pgd_eps_{eps}/{i:02d}.png"
            source = folder / f"imprint_live/cross_imprint/{i:02d}_s150.png"
            side = read(png.with_suffix(".json"))
            prov = side["provenance"]
            validate_id(prov, bid, i, expected)
            require(digest(png) == side["png_sha256"] and digest(source) == prov["imprint_sha256"]
                    and meta[i]["png_sha256"] == prov["release_sha256"] and prov["arm"] == arm
                    and type(prov["eps_255"]) is int and prov["eps_255"] == eps
                    and type(prov["cover_uid"]) is int and prov["cover_uid"] == covers[i] and is_sha(prov["target_sha256"])
                    and all(prov[k] == v for k, v in doc["provenance"].items()), "Invalid D2 sidecar provenance")
            with Image.open(source) as src, Image.open(png) as adv:
                require(src.mode == adv.mode == "RGB" and src.size == adv.size
                        and max(hi for _, hi in ImageChops.difference(src, adv).getextrema()) <= eps, "D2 RGB budget exceeded")
    return Counter((r["arm"], r["track"], r["point"], r["condition"], r["post_pc_accept"]) for r in doc["d1_other"])


def run(root, release_sha, recovery_sha=None):
    sealed = root / "confirm128"
    markers = completion_markers(sealed)
    if not all(p.is_file() for p in markers):
        return {"status": "STILL_SEALED"}
    try:
        verify_recovery(root, release_sha, recovery_sha)
        frozen, _, pc, _, keys, pins = load_release(root, release_sha)
        custody = []
        for slot, marker in zip(BLOCKS_BY_GPU, markers):
            m = read(marker)
            require(type(m["gpu_slot"]) is int and m["gpu_slot"] == slot and m["provenance"] == pins
                    and m["release_sha256"] == release_sha and m["recovery_sha256"] == recovery_sha
                    and set(m["blocks"]) == set(map(str, BLOCKS_BY_GPU[slot])),
                    f"Invalid completion marker for GPU {slot}")
            for bid in BLOCKS_BY_GPU[slot]:
                require(digest(root / f"private_keys/confirm128_{bid}.pkl") == keys[str(bid)], f"Key digest mismatch for block {bid}")
                p = sealed / f"block_{bid}.json"
                require(digest(p) == m["blocks"][str(bid)], f"Block ledger digest mismatch for block {bid}")
                custody.append((slot, bid, p))
        extra = Counter()
        for slot, bid, path in custody:
            extra.update(verify_production_block(sealed, slot, bid, read(path), frozen, pc))
        report = reconcile(sealed, frozen, pins["manifest_sha256"], pins["calibration_sha256"], keys)
        if report["status"] == "AUDIT_PASSED":
            report["secondary_post_pc"] = {"/".join(key): {"n": 128, "accepted": extra[(*key, True)]}
                                           for key in sorted({k[:-1] for k in extra})}
        return report
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as err:
        return {"status": "BLOCKED_BY_AUDIT", "diagnostic": str(err)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--release-sha256", required=True)
    ap.add_argument("--recovery-sha256", required=True)
    args = ap.parse_args()
    result = run(args.root, args.release_sha256, args.recovery_sha256)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["status"] == "AUDIT_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
