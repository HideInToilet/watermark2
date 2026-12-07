"""Audit Gate C artifacts before computing any confirmation endpoint."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Tuple, Optional

import numpy as np

from stageC2_pgd_pc import (
    C2_ARMS, C2_BUDGETS, COMMON_COCO_POS, PC_CONDITIONS, VERDICTS, cohort_accounting, file_sha256, post_pc_verdict,
)


ADJ, DCT, APP_D = "adjswap_tail_1024_64", "dct_tail_r24_2048_128", "tripwire_appD_dinov2_128"
FULL, FAR = "tripwire_full_sscd_128", "farswap_tail_1024_64"
# SHA-256 of the sorted CORE_ARMS spec for each arm in the frozen C1 producer at fdc8ea8.
ARM_CONFIG = {
    ADJ: "e9d9d2e3a5648a4ca275096e40a972e06123dd2a39454b23f98cf1b64b6c0187",
    DCT: "e0e59023c158ab5971feee33b206302bb75592854d02e022a2764f64da9cb54e",
    APP_D: "6d6399ea86ad54af309ca4f038445fbbf33a20d2bf1b8344fede2e5f0093bac8",
    FULL: "2847fd2aa60437d44a4050f89e571948166d67b175e89c2a6b1fd5874e858be4",
    FAR: "beebeda5b9a8586c7164406e7df0567bb3edbc0fc0921b0cc0d42bdfa48815ab",
    "dct_tail_r24_1024_64": "de9361276be7226683bd7a5db97c2ba17b0686e48b0d905a079876873a35dd6e",
    "native_gspp_spatial": "3c8b7e2d69f40299b3c0aea891f7a6f1486cf0b30872f21a652cf5fa34766d55",
    "native_gspp_dct": "0bcc738f14cc7ba101f03c0eca538288ad32dca2f77018ab1ec1bf0226327690",
}
TRIPWIRE_5 = ("jpeg70", "blur3", "noise001", "median7", "resize05")
DIST_9 = ("jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7", "resize05", "bright2", "erasing25")
CORE_CONDS = ("clean", *DIST_9, "vae_rt", "regen_s06", "reprompt_sd21", "reprompt_sd15", "scrub_mag",
              "scrub_q25", "reflect05")
VAE100_CORE_CONDS = ("clean", "jpeg25", "blur3", "regen_s06", "reprompt_sd21", "scrub_mag", "reflect05")
VAE100_ARMS = {ADJ, DCT, APP_D}
HEADLINE_ARMS = {ADJ, APP_D}
BLOCKS = range(5)
ALL_POS = list(range(20))
NESTED_POS = [0, 1, 2, 3, 10, 11, 12, 13]
IMPRINT_ARMS = {arm: ALL_POS if arm in HEADLINE_ARMS else NESTED_POS for arm in (ADJ, APP_D, DCT, FULL, FAR)}
STRATA = ("sibling_imprint", "cross_imprint")
TAGS = ("s150", "s151")
FID_METRICS = ("psnr", "lpips", "post_loss")
PLAIN, VAE = "plain_ddim50", "vae100_ddim50"
REG_OPS = {"reg_q99", "reg_q999"}
MATCH_OPS = {"t94", "t90"}
FROZEN_DIR = Path(__file__).resolve().parent / "stageC1_frozen"
C2_SCHEMA_VERSION = 1


class ArtifactError(ValueError):
    def __init__(self, field, detail, category="schema"):
        super().__init__(detail)
        self.field = field
        self.category = category


def check(condition, field, detail, category="schema"):
    if not condition:
        raise ArtifactError(field, detail, category)


def match(got, expected, field, category="provenance"):
    check(got == expected, field, f"Expected {expected!r}, found {got!r}", category)


def match_uid(got, expected, field):
    check(type(got) is type(expected) and got == expected, field,
          f"Expected {expected!r}, found {got!r}", "provenance")


def is_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def number(value, field, lo=-math.inf, hi=math.inf):
    check(type(value) in (int, float) and math.isfinite(value) and lo <= value <= hi,
          field, f"Expected a finite number in [{lo}, {hi}]")


def integer(value, field, lo, hi):
    check(type(value) is int and lo <= value <= hi, field, f"Expected an integer in [{lo}, {hi}]")


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        check(key not in result, key, "Duplicate JSON key")
        result[key] = value
    return result


def reject_nonfinite(token):
    raise ArtifactError("", f"Nonfinite JSON constant {token}")


class Audit:
    def __init__(self):
        self.issues = []
        self.digests = {}

    def record(self, stage, path, category, field, detail):
        self.issues.append({
            "stage": stage, "path": str(path), "category": category, "field": field, "detail": detail,
        })

    def attempt(self, stage, path, operation):
        try:
            return operation()
        except ArtifactError as exc:
            self.record(stage, path, exc.category, exc.field, str(exc))
        except FileNotFoundError as exc:
            self.record(stage, path, "missing_file", "", str(exc))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            self.record(stage, path, "schema", "", f"{type(exc).__name__}: {exc}")
        return None

    def json(self, stage, path, validate=lambda value: value):
        def load():
            value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicate_keys,
                               parse_constant=reject_nonfinite)
            check(isinstance(value, dict), "", "Expected a JSON object")
            return validate(value)

        return self.attempt(stage, path, load)

    def digest(self, path):
        if path not in self.digests:
            self.digests[path] = file_sha256(path)
        return self.digests[path]

    def image(self, stage, path, digest):
        def verify():
            check(is_sha(digest), "sha256", "Expected a recorded SHA-256 digest")
            actual = self.digest(path)
            match(actual, digest, "sha256")
            return actual

        return self.attempt(stage, path, verify)


def ordered_image_digest(digests):
    return hashlib.sha256("|".join(digests).encode()).hexdigest()


def expected_sources(manifest, protocol):
    blocks = manifest["splits"]["confirm100_blocks"]
    match([b["block_id"] for b in blocks], list(BLOCKS), "confirm100_blocks", "schema")
    out = {}
    all_indices = []
    for block in blocks:
        indices = block["indices"]
        match(len(indices), 20, "indices", "schema")
        for idx in indices:
            integer(idx, "source index", 0, len(protocol["sources"]) - 1)
        all_indices.extend(indices)
        source_rows = [protocol["sources"][idx] for idx in indices]
        match([r["dataset"] for r in source_rows], ["COCO"] * 10 + ["SDP"] * 10, "source datasets")
        for row in source_rows:
            uid = row.get("uid")
            check((type(uid) is str and bool(uid)) or (type(uid) is int and uid >= 0),
                  "uid", "Expected a non-empty string or a non-negative integer source UID")
        out[block["block_id"]] = {pos: (r["uid"], r["dataset"]) for pos, r in enumerate(source_rows)}
    check(len(set(all_indices)) == len({uid for block in out.values() for uid, _ in block.values()}) == 100,
          "sources", "Confirmation requires 100 unique indices and source UIDs")
    return out


def expected_cohort(manifest_sha, cal_sha):
    return {
        "manifest_sha256": manifest_sha, "cal_sha256": cal_sha, "force_nested": False,
        "arms": {
            arm: {"pos_list": pos, "n_per_block": len(pos), "n_total": 5 * len(pos),
                  "coco_pos": [p for p in pos if p < 10], "sdp_pos": [p for p in pos if p >= 10],
                  "is_headline": arm in HEADLINE_ARMS}
            for arm, pos in IMPRINT_ARMS.items()
        },
    }


def validate_calibration(cal, manifest, frozen):
    match(cal["manifest_sha256"], frozen["manifest_sha256"], "manifest_sha256")
    match(cal["aux_fit_sha256"], frozen["aux_fit_sha256"], "aux_fit_sha256")
    match(cal["split"], "cal50", "split")
    match(cal["n_cal"], 50, "n_cal", "schema")
    match(set(cal["arms"]), set(ARM_CONFIG), "arms", "schema")
    for proj in ("Q64_sha256", "Q128_sha256"):
        check(is_sha(cal[proj]), proj, "Invalid projection digest")
        match(cal[proj], manifest["public_projections"][proj], proj)
    for arm, value in cal["arms"].items():
        for track in (PLAIN, VAE) if arm in VAE100_ARMS else (PLAIN,):
            for op in ("primary_94", "primary_90", "sym_94", "sym_90", "registry_q99", "registry_q999"):
                config = value[track][op]
                check(config["feasible"] is True, f"{arm}.{track}.{op}", "Frozen operating point is infeasible")
                number(config["threshold"], f"{arm}.{track}.{op}.threshold")
            if arm == APP_D:
                number(value[track]["native_aux_995_th"], f"{track}.native_aux_995_th")
    return cal


def validate_id(row, bid, pos, expected, *, has_block=True):
    label = f"rows[{pos}]"
    if has_block:
        integer(row["block_id"], f"{label}.block_id", bid, bid)
    integer(row["pos"], f"{label}.pos", pos, pos)
    match_uid(row["source_uid"], expected[pos][0], f"{label}.source_uid")
    match(row["dataset"], expected[pos][1], f"{label}.dataset")


def inspect_rows(rows, positions, field="rows"):
    check(isinstance(rows, list), field, "Expected a row list")
    match([r["pos"] for r in rows], positions, f"{field}.pos", "accounting")


def validate_prep(obj, bid, arm, expected):
    match(obj["arm"], arm, "arm")
    integer(obj["block_id"], "block_id", bid, bid)
    integer(obj["n"], "n", 20, 20)
    rows = obj["rows"]
    inspect_rows(rows, ALL_POS)
    for pos, row in enumerate(rows):
        validate_id(row, bid, pos, expected, has_block=False)
        for metric in ("cos_z", "energy_l2_sq", "ll_leak_frac", "lpips_p12", "sscd_p12"):
            number(row[metric], f"rows[{pos}].{metric}")
        check(type(row["fallback"]) is bool, f"rows[{pos}].fallback", "Expected a boolean")
        check(is_sha(row["png_sha256"]), f"rows[{pos}].png_sha256", "Invalid release image digest")
    return rows


def validate_provenance(audit, path, stage, got, expected):
    check(isinstance(got, dict), "provenance", "Expected a provenance object")
    for field, value in expected.items():
        if value is not None and got.get(field) != value:
            audit.record(stage, path, "provenance", f"provenance.{field}",
                         f"Expected {value!r}, found {got.get(field)!r}")


def validate_fidelity(audit, path, obj, bid, arm, stratum, expected, provenance):
    positions = IMPRINT_ARMS[arm]
    match(obj["arm"], arm, "arm")
    integer(obj["block_id"], "block_id", bid, bid)
    match(obj["stratum"], stratum, "stratum")
    match(obj["pos_list"], positions, "pos_list", "accounting")
    integer(obj["n_samples"], "n_samples", len(positions), len(positions))
    validate_provenance(audit, path, "C1_fidelity", obj["provenance"], provenance)
    rows = obj["rows"]
    inspect_rows(rows, positions)
    hashes = {tag: [] for tag in TAGS}
    for row, pos in zip(rows, positions):
        validate_id(row, bid, pos, expected, has_block=False)
        for tag in TAGS:
            for metric in FID_METRICS:
                number(row[f"{metric}_{tag}"], f"rows[{pos}].{metric}_{tag}")
            hashes[tag].append(audit.image("C1_fidelity", path.parent / f"{pos:02d}_{tag}.png", row[f"sha256_{tag}"]))
    return rows, {tag: ordered_image_digest(ds) if all(ds) else None for tag, ds in hashes.items()}


def ledger_schedule(arm):
    for cond in CORE_CONDS:
        yield "eval_core", cond, PLAIN, ALL_POS
        if arm in VAE100_ARMS and cond in VAE100_CORE_CONDS:
            yield "eval_core", cond, VAE, ALL_POS
    if arm in IMPRINT_ARMS:
        for stratum in STRATA:
            for tag in TAGS:
                cond = f"{stratum}_{tag}"
                yield "imprint_live", cond, PLAIN, IMPRINT_ARMS[arm]
                if arm in VAE100_ARMS and tag == "s150":
                    yield "imprint_live", cond, VAE, IMPRINT_ARMS[arm]


def validate_verdicts(row, arm, sign):
    base = "Watermarked" if sign else "Unwatermarked"
    match(row["bare_gspp_verdict"], base, "bare_gspp_verdict", "accounting")
    native_sign_only = arm.startswith("native_gspp") and sign
    for field, ops in (
        ("verdicts_registry", REG_OPS),
        ("verdicts_primary", REG_OPS if native_sign_only else MATCH_OPS | ({"t995_aux"} if arm == APP_D else set())),
        ("verdicts_sym", REG_OPS if native_sign_only else MATCH_OPS),
    ):
        verdicts = row[field]
        check(isinstance(verdicts, dict) and set(verdicts) == ops, field, f"Expected verdict fields {sorted(ops)}",
              "accounting")
        check(all(v in VERDICTS for v in verdicts.values()), field, "Unknown verdict bucket", "accounting")
        check(sign or all(v == "Unwatermarked" for v in verdicts.values()), field,
              "A missing sign detection must be Unwatermarked", "accounting")
    if native_sign_only:
        for field in ("verdicts_primary", "verdicts_sym"):
            match(row[field], row["verdicts_registry"], field, "accounting")


def validate_ledger(audit, path, obj, bid, arm, cond, track, positions, expected, provenance):
    for field, value in (("arm", arm), ("condition", cond), ("track", track), ("key_id", f"confirm_block_{bid}")):
        match(obj[field], value, field)
    integer(obj["block_id"], "block_id", bid, bid)
    for field in ("n_rows", "n_expected"):
        check(type(obj[field]) is int and obj[field] == len(positions), field, "Wrong row count", "accounting")
    match(obj["pos_list"], positions, "pos_list", "accounting")
    validate_provenance(audit, path, "C1_ledger", obj["provenance"], provenance)
    rows = obj["rows"]
    inspect_rows(rows, positions)
    for row, pos in zip(rows, positions):
        validate_id(row, bid, pos, expected)
        for field in ("sign_detected", "exact_idx", "wrong_idx", "prc_word_exact", "slot_sync_exact",
                      "ecc_decoded", "ecc_exact", "ecc_wrong", "ref_tampered", "veto_triggered"):
            check(type(row[field]) is bool, f"rows[{pos}].{field}", "Expected a boolean")
        for field in ("Z1_all", "Z2_all", "T_orig", "snr_hat", "score_primary_raw", "score_sym_raw", "registry_score"):
            if row[field] is not None:
                number(row[field], f"rows[{pos}].{field}")
        try:
            validate_verdicts(row, arm, row["sign_detected"])
        except ArtifactError as exc:
            audit.record("C1_ledger", path, exc.category, f"rows[{pos}].{exc.field}", str(exc))
    return rows


def audit_c1(audit, c1_dir, expected, frozen, keys):
    collected, prep, fidelity = {}, {}, {}
    confirm = c1_dir / "confirm100"
    for arm, arm_sha in ARM_CONFIG.items():
        for bid in BLOCKS:
            root = confirm / f"block_{bid}/arms/{arm}"
            path = root / "prep_meta.json"
            prep_rows = audit.json("C1_prep", path, lambda obj: validate_prep(obj, bid, arm, expected[bid]))
            release_digest = None
            if prep_rows is not None:
                prep[(arm, bid)] = prep_rows
                hashes = [audit.image("C1_prep", root / f"images/{r['pos']:02d}.png", r["png_sha256"])
                          for r in prep_rows]
                if all(hashes):
                    release_digest = ordered_image_digest(hashes)
            base = {k: frozen[k] for k in ("cal_sha256", "manifest_sha256")}
            base.update(key_sha256=keys.get(str(bid)), arm_config_sha256=arm_sha)
            imprint_hashes = {}
            if arm in IMPRINT_ARMS:
                imp_prov = {**base, "pos_list": IMPRINT_ARMS[arm],
                            "opt_precision": "bf16_channels_last_reentrant_tail2_lr001"}
                for stratum in STRATA:
                    path = root / "imprint_live" / stratum / "imprint_fidelity.json"
                    result = audit.json("C1_fidelity", path, lambda obj: validate_fidelity(
                        audit, path, obj, bid, arm, stratum, expected[bid], imp_prov,
                    ))
                    if result is not None:
                        rows, hashes = result
                        fidelity[(arm, bid, stratum)] = rows
                        imprint_hashes.update({f"{stratum}_{tag}": digest for tag, digest in hashes.items()})

            for subdir, cond, track, positions in ledger_schedule(arm):
                path = root / subdir / f"{cond}__{track}.json"
                prov = ({**base, "rel_images_sha256": release_digest} if subdir == "eval_core"
                        else {**imp_prov, "images_sha256": imprint_hashes.get(cond)})
                rows = audit.json("C1_ledger", path, lambda obj: validate_ledger(
                    audit, path, obj, bid, arm, cond, track, positions, expected[bid], prov,
                ))
                if rows is not None:
                    collected.setdefault((arm, cond, track), []).extend(rows)
    return collected, prep, fidelity


def paired_diff_bootstrap_ci(
    a_bin: np.ndarray,
    b_bin: np.ndarray,
    block_ids: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261203,
) -> Dict[str, Any]:
    """Paired prompt-level difference (a - b) with percentile 95% CI, McNemar counts, and all 5 block diffs."""
    a = np.asarray(a_bin, dtype=np.float64)
    b = np.asarray(b_bin, dtype=np.float64)
    blks = np.asarray(block_ids, dtype=np.int64)
    assert len(a) == len(b) == len(blks) and len(a) > 0
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = diff[idx].mean(axis=1)
    by_block = {}
    for bid in np.unique(blks):
        m = blks == bid
        if np.any(m):
            by_block[str(bid)] = {
                "n": int(m.sum()),
                "mean_a": float(a[m].mean()),
                "mean_b": float(b[m].mean()),
                "diff_a_minus_b": float(diff[m].mean()),
                "a1_b0": int(np.sum((a[m] == 1) & (b[m] == 0))),
                "a0_b1": int(np.sum((a[m] == 0) & (b[m] == 1))),
            }
    return {
        "n": int(len(a)),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff_a_minus_b": float(diff.mean()),
        "ci95_lo": float(np.quantile(boots, 0.025)),
        "ci95_hi": float(np.quantile(boots, 0.975)),
        "a1_b0": int(np.sum((a == 1) & (b == 0))),
        "a0_b1": int(np.sum((a == 0) & (b == 1))),
        "by_block": by_block,
    }


def join_paired_rows(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    expected_n: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Join two condition row lists STRICTLY by (block_id, source_uid) — never by raw array order!"""
    def pair_key(row):
        uid = row["source_uid"]
        return int(row["block_id"]), type(uid), uid

    map_a = {pair_key(r): r for r in rows_a}
    map_b = {pair_key(r): r for r in rows_b}
    assert len(map_a) == len(rows_a), "Duplicate (block_id, source_uid) in rows_a!"
    assert len(map_b) == len(rows_b), "Duplicate (block_id, source_uid) in rows_b!"
    shared = sorted(
        set(map_a.keys()) & set(map_b.keys()),
        key=lambda k: (k[0], int(map_a[k]["pos"])),
    )
    if expected_n is not None:
        assert len(shared) == expected_n, f"Paired join count mismatch: got {len(shared)}, expected {expected_n}"
    else:
        assert len(shared) == min(len(map_a), len(map_b)), (
            f"Incomplete paired overlap: shared={len(shared)}, len_a={len(map_a)}, len_b={len(map_b)}"
        )
    for k in shared:
        assert int(map_a[k]["pos"]) == int(map_b[k]["pos"]), f"Pos mismatch on {k}"
        assert str(map_a[k]["dataset"]) == str(map_b[k]["dataset"]), f"Dataset mismatch on {k}"
    return [map_a[k] for k in shared], [map_b[k] for k in shared]


def summarize_rows(rows: List[Dict[str, Any]], field: str = "verdicts_primary", op: Optional[str] = "t94") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    cnt = {v: 0 for v in VERDICTS}
    by_ds = {"COCO": {v: 0 for v in VERDICTS}, "SDP": {v: 0 for v in VERDICTS}}
    by_blk = {b: {v: 0 for v in VERDICTS} for b in range(5)}
    veto_cnt = 0
    z1_vals = []
    idx_ex = idx_wr = prc_ex = slot_ex = ecc_ex = ecc_wr = sign_det = 0

    for r in rows:
        vd = r[field] if op is None else r[field][op]
        if vd not in cnt:
            continue
        cnt[vd] += 1
        ds = r.get("dataset", "UNK")
        if ds in by_ds:
            by_ds[ds][vd] += 1
        bid = int(r.get("block_id", -1))
        if bid in by_blk:
            by_blk[bid][vd] += 1
        if r.get("veto_triggered"):
            veto_cnt += 1
        if r.get("Z1_all") is not None:
            z1_vals.append(float(r["Z1_all"]))
        if r.get("sign_detected"):
            sign_det += 1
        if r.get("exact_idx"):
            idx_ex += 1
        if r.get("wrong_idx"):
            idx_wr += 1
        if r.get("prc_word_exact"):
            prc_ex += 1
        if r.get("slot_sync_exact"):
            slot_ex += 1
        if r.get("ecc_exact"):
            ecc_ex += 1
        if r.get("ecc_wrong"):
            ecc_wr += 1

    total_v = sum(cnt.values())
    assert total_v == n, f"Accounting mismatch: sum(verdicts)={total_v} != n={n}"

    blk_wm_rates, blk_fg_rates = [], []
    by_blk_summary = {}
    for b in range(5):
        nb = sum(by_blk[b].values())
        if nb > 0:
            wmr = by_blk[b]["Watermarked"] / nb
            fgr = by_blk[b]["Forged"] / nb
            blk_wm_rates.append(wmr)
            blk_fg_rates.append(fgr)
            by_blk_summary[str(b)] = {
                "n": nb,
                "verdicts": by_blk[b],
                "accept_rate": wmr,
                "alert_rate": fgr,
            }

    return {
        "n": n,
        "sign_det": sign_det,
        "idx_exact": idx_ex,
        "idx_wrong": idx_wr,
        "prc_word_exact": prc_ex,
        "slot_sync_exact": slot_ex,
        "ecc_exact": ecc_ex,
        "ecc_wrong": ecc_wr,
        "veto_count": veto_cnt,
        "Z1_min": float(min(z1_vals)) if z1_vals else None,
        "Z1_mean": float(np.mean(z1_vals)) if z1_vals else None,
        "verdicts": cnt,
        "accept_rate": cnt["Watermarked"] / n,
        "alert_rate": cnt["Forged"] / n,
        "block_accept_mean": float(np.mean(blk_wm_rates)) if blk_wm_rates else None,
        "block_accept_std": float(np.std(blk_wm_rates, ddof=1)) if len(blk_wm_rates) > 1 else 0.0,
        "block_alert_mean": float(np.mean(blk_fg_rates)) if blk_fg_rates else None,
        "block_alert_std": float(np.std(blk_fg_rates, ddof=1)) if len(blk_fg_rates) > 1 else 0.0,
        "by_dataset": by_ds,
        "by_block": by_blk_summary,
    }


def audit_c3(obj, manifest, frozen, keys):
    nulls = manifest["null_2000_disjoint"]
    integer(obj["n_nulls"], "n_nulls", 2000, 2000)
    check(len(nulls) == 2000 and len({row["file_sha256"] for row in nulls}) == 2000
          and all(is_sha(row["file_sha256"]) for row in nulls), "null_2000_disjoint",
          "Expected 2,000 distinct frozen null image digests")
    null_ids = [str(row.get("source_id", row.get("image_id", row["file_name"]))) for row in nulls]
    match(len(set(null_ids)), 2000, "null source IDs", "accounting")
    match(obj["manifest_sha256"], frozen["manifest_sha256"], "manifest_sha256")
    match(obj["cal_sha256"], frozen["cal_sha256"], "cal_sha256")
    match(obj["saved_confirmation_key_sha256"], {f"confirm_block_{b}": d for b, d in keys.items()},
          "saved_confirmation_key_sha256")
    check(isinstance(obj["host"], str) and obj["host"], "host", "Missing execution host")
    number(obj["elapsed_sec"], "elapsed_sec", 0)
    raw, ba = obj["gateC_raw_match_point"], obj["gspp_decoded_stream_majority_vote_ba181"]
    integer(raw["gs_raw_thresh"], "gs_raw_thresh", 4312, 4312)
    number(raw["ideal_iid_binomial_bit_tail"], "ideal_iid_binomial_bit_tail", 9.53e-7, 9.55e-7)
    check(ba["gs_maj_rule"].startswith("BA > 181/256") and "GS++-decoded" in ba["scope_note"],
          "gs_maj_rule", "Expected the GS++-decoded-stream majority-vote diagnostic")

    for raw_point, point, records in (
        (True, raw, obj["hit_records_raw4312"]), (False, ba, obj["hit_records_ba181"]),
    ):
        check(isinstance(records, list), "hit_records", "Expected a list of hit records")
        seen = set()
        for row in records:
            i, b, carrier = row["null_idx"], row["key_block"], row["carrier"]
            integer(i, "null_idx", 0, 1999)
            integer(b, "key_block", 0, 4)
            check(carrier in ("spatial", "dct") and (i, b, carrier) not in seen,
                  "hit_records", "Invalid or duplicate null hit", "accounting")
            seen.add((i, b, carrier))
            match(str(row["source_id"]), null_ids[i], "source_id")
            integer(row["gs_raw"], "gs_raw", 4312 if raw_point else 0, 8192)
            integer(row["gs_maj"], "gs_maj", 0 if raw_point else 182, 256)
            if raw_point:
                check(row["verdict_t94"] in VERDICTS, "verdict_t94", "Unknown verdict", "accounting")
        for carrier in ("spatial", "dct"):
            panel = point[carrier]
            hits = [row for row in records if row["carrier"] == carrier]
            fields = "per_key_sign_hits" if raw_point else "per_key_hits"
            counts = [sum(row["key_block"] == bid for row in hits) for bid in BLOCKS]
            match(panel[fields], counts, f"{carrier}.{fields}", "accounting")
            union = len({row["null_idx"] for row in hits})
            match(panel["union_5keys_hits"], union, f"{carrier}.union_5keys_hits", "accounting")
            maxima = panel["per_key_max_gs_raw" if raw_point else "per_key_max_gs_maj"]
            match(len(maxima), 5, f"{carrier}.maxima", "schema")
            for maximum, count in zip(maxima, counts):
                threshold = 4312 if raw_point else 182
                integer(maximum, f"{carrier}.maximum", 0, 8192 if raw_point else 256)
                match(maximum >= threshold, bool(count), f"{carrier}.maximum", "accounting")
            check_null_bound(panel["union_5keys_95ub"], union)
            if raw_point:
                bounds = panel["per_key_95ub"]
                match(len(bounds), 5, f"{carrier}.per_key_95ub", "schema")
                for bound, count in zip(bounds, counts):
                    check_null_bound(bound, count)
                for field, verdicts in (("per_key_accepts_t94", {"Watermarked"}),
                                        ("per_key_alerts_t94", {"Forged", "Unverified"})):
                    match(panel[field], [sum(r["key_block"] == b and r["verdict_t94"] in verdicts for r in hits)
                                         for b in BLOCKS], f"{carrier}.{field}", "accounting")
        union = point["both_carriers_photo_union"]
        hit_count = len({row["null_idx"] for row in records})
        field = "union_5keys_both_carriers_sign_hits" if raw_point else "union_5keys_both_carriers_hits"
        match(union[field], hit_count, field, "accounting")
        check_null_bound(union["union_5keys_both_carriers_95ub"], hit_count)
        if raw_point:
            for suffix, verdicts in (("accepts_t94", {"Watermarked"}), ("alerts_t94", {"Forged", "Unverified"})):
                field = f"union_5keys_both_carriers_{suffix}"
                match(union[field], len({r["null_idx"] for r in records if r["verdict_t94"] in verdicts}),
                      field, "accounting")
    return obj


def check_null_bound(bound, count):
    number(bound, "95ub", count / 2000, 1)
    if count == 0:
        check(math.isclose(bound, 1.0 - 0.05 ** (1.0 / 2000), rel_tol=1e-9),
              "95ub", "Incorrect zero-event 95% upper bound", "accounting")


def validate_purifier(obj):
    for field, value in {
        "pipeline_class": "StableDiffusionImg2ImgPipeline", "scheduler_class": "DPMSolverMultistepScheduler",
        "solver_order": 1, "num_inference_steps_total": 200, "strength": 0.05,
        "n_denoising_steps": 10, "guidance_scale": 1.0, "prompt": "",
        "vae_encode_mode": "posterior_sample_seeded_via_img2img_prepare_latents",
    }.items():
        match(obj[field], value, f"purifier_metadata.{field}")
    steps = obj["timesteps"]
    match(len(steps), 10, "purifier_metadata.timesteps", "schema")
    check(all(type(step) is int and 0 <= step < 1000 for step in steps)
          and all(a > b for a, b in zip(steps, steps[1:])), "purifier_metadata.timesteps", "Invalid timestep list")
    match(steps[0], obj["init_timestep"], "purifier_metadata.init_timestep")
    for field in ("signal_scale_init", "noise_std_init", "alpha_cumprod_init"):
        number(obj[field], f"purifier_metadata.{field}", 0, 1)


def validate_pc_calibration(obj, frozen):
    integer(obj["n_disjoint_clean"], "n_disjoint_clean", 100, 100)
    validate_purifier(obj["purifier_metadata"])
    for field, value in frozen.items():
        match(obj["provenance"][field], value, f"provenance.{field}")
    for metric, hi in (("sscd_cos_drift", 2.000001), ("sscd_q64_ham", 64),
                       ("sscd_q128_ham", 128), ("dinov2_128_ham", 128)):
        number(obj[f"{metric}_max"], f"{metric}_max", -1e-6 if metric == "sscd_cos_drift" else 0, hi)
        number(obj[f"{metric}_q99"], f"{metric}_q99", -1e-6 if metric == "sscd_cos_drift" else 0, obj[f"{metric}_max"])
    for field in ("aux_cal_realized_or_alarm_q64", "aux_cal_realized_or_alarm_q128", "aux_cal_realized_alarm_dino"):
        integer(obj[field], field, 0, 100)
    codes = obj["provenance"]["code_sha256"]
    match(set(codes), {"c2", "c1", "core"}, "provenance.code_sha256", "schema")
    for name, sha in codes.items():
        check(is_sha(sha), f"provenance.code_sha256.{name}", "Invalid code digest")
    for name, hashes in obj["provenance"]["hash_implementations"].items():
        check(bool(hashes) and all(is_sha(sha) for sha in hashes.values()), name, "Missing model digests")
    match(set(obj["provenance"]["hash_implementations"]), {"sscd", "dinov2_128"}, "hash_implementations", "schema")
    return obj


def validate_pc_panel(audit, path, panel, scheduled, expected, tau_ham, tau_cos, arm, audit_inputs):
    rows = panel["rows"]
    check(isinstance(rows, list), "rows", "Expected a row list")
    match([(r["block_id"], r["pos"]) for r in rows], scheduled, "rows.identity", "accounting")
    bit_count = 64 if arm == ADJ else 128

    def validate_row(row, bid, pos):
        validate_id(row, bid, pos, expected[bid])
        check(row["error"] is None, f"rows[{bid},{pos}].error", str(row["error"]), "execution")
        pre = row["pre_pc_v94"]
        check(pre in VERDICTS, "pre_pc_v94", "Unknown pre-PC verdict", "accounting")
        drift = row["drift"]
        integer(drift["ham_bits"], "drift.ham_bits", 0, bit_count)
        if arm != APP_D:
            number(drift["cos_drift"], "drift.cos_drift", -1e-6, 2.000001)
        ham = drift["ham_bits"] > tau_ham
        cos = None if arm == APP_D else drift["cos_drift"] > tau_cos
        check(row["pc_ham_flag"] is ham and row["pc_cos_flag"] is cos, "pc_flags", "Incorrect PC flags", "accounting")
        flag = ham or cos is True
        check(row["pc_flag"] is flag, "pc_flag", "Incorrect combined PC flag", "accounting")
        match(row["post_pc_v94"], post_pc_verdict(pre, flag), "post_pc_v94", "accounting")
        for field in ("sign_detected", "ecc_decoded", "veto_triggered", "index_recovered"):
            check(type(row[field]) is bool, field, "Expected a boolean")
        index = row["index_hat"]
        if index is not None:
            integer(index, "index_hat", 0, 2**32 - 1)
        check(row["index_recovered"] is (index == pos), "index_recovered", "Incorrect index recovery flag", "accounting")
        integer(row["gs_raw_match"], "gs_raw_match", 0, 8192)
        if not row["sign_detected"]:
            check(index is None and pre == "Unwatermarked", "sign_detected", "Verdict contradicts sign decision",
                  "accounting")
        if audit_inputs is not None:
            audit_inputs(row)

    for row, (bid, pos) in zip(rows, scheduled):
        audit.attempt("C2_row", path, lambda: validate_row(row, bid, pos))
    expected_counts = cohort_accounting(rows)
    for field, result in expected_counts.items():
        if field != "rows":
            match(panel[field], result, f"panel.{field}", "accounting")
    summary = {k: value for k, value in panel.items() if k != "rows"}
    if audit_inputs is not None and all(r["error"] is None for r in rows):
        def hamming_means(group):
            before = sum(r["target_hamming_before"] for r in group)
            after = sum(r["target_hamming_after"] for r in group)
            return {
                "n": len(group), "bits": bit_count, "mean_before": before / len(group),
                "mean_after": after / len(group), "mean_reduction": (before - after) / len(group),
            }

        summary["target_hamming"] = hamming_means(rows)
        summary["matched_coco20"] = {
            **summary["matched_coco20"], "target_hamming": hamming_means([r for r in rows if r["pos"] in COMMON_COCO_POS]),
        }
    return summary


def audit_c2(audit, c2_dir, c1_dir, expected, frozen, keys):
    pc_path = c2_dir / "pc_disjoint_cal100.json"
    cal = audit.json("C2_calibration", pc_path, lambda obj: validate_pc_calibration(obj, frozen))
    cal_digest = audit.attempt("C2_calibration", pc_path, lambda: audit.digest(pc_path)) if cal is not None else None
    panels = {}
    for arm in C2_ARMS:
        path = c2_dir / f"pgd_pc_{arm}_released.json"
        obj = audit.json("C2_report", path)
        if obj is None:
            continue
        coco = [pos for pos in IMPRINT_ARMS[arm] if pos < 10]
        scheduled = [(b, pos) for b in BLOCKS for pos in coco]

        def validate_header():
            integer(obj["schema_version"], "schema_version", C2_SCHEMA_VERSION, C2_SCHEMA_VERSION)
            match(obj["status"], "COMPLETE", "status", "execution")
            match(obj["arm"], arm, "arm")
            match(obj["target_mode"], "released", "target_mode")
            for field, value in {**frozen, "key_sha256": keys, "arm_config_sha256": ARM_CONFIG[arm]}.items():
                match(obj[field], value, field)
            match(obj["coco_positions_by_block"], {str(b): coco for b in BLOCKS}, "coco_positions_by_block")
            n = len(scheduled)
            for field in ("n_coco_confirm", "expected_n_coco"):
                integer(obj[field], field, n, n)
            check(is_sha(obj["pgd_config_sha256"]), "pgd_config_sha256", "Invalid PGD config digest")
            validate_purifier(obj["purifier_metadata"])
            number(obj["tau_pc_ham"], "tau_pc_ham", 0, 64 if arm == ADJ else 128)
            number(obj["tau_pc_cos"], "tau_pc_cos", -1e-6, 2.000001)
            if cal is not None:
                match(obj["pc_cal_sha256"], cal_digest, "pc_cal_sha256")
                match(obj["purifier_metadata"], cal["purifier_metadata"], "purifier_metadata")
                ham_field = {ADJ: "sscd_q64_ham_q99", DCT: "sscd_q128_ham_q99", APP_D: "dinov2_128_ham_q99"}[arm]
                match(obj["tau_pc_ham"], cal[ham_field], "tau_pc_ham")
                match(obj["tau_pc_cos"], cal["sscd_cos_drift_q99"], "tau_pc_cos")
            return True

        valid_header = audit.attempt("C2_report", path, validate_header)

        def verify_pgd_inputs(row, eps):
            bid, pos = row["block_id"], row["pos"]
            source = c1_dir / f"confirm100/block_{bid}/arms/{arm}"
            audit.image("C2_row", source / f"images/{pos:02d}.png", row["release_sha256"])
            audit.image("C2_row", source / f"imprint_live/cross_imprint/{pos:02d}_s150.png", row["imprint_sha256"])
            adv = c2_dir / f"released/{arm}/eps_{eps}/b{bid}_k{pos:02d}.png"
            audit.image("C2_row", adv, row["adversarial_sha256"])
            integer(row["linf_255"], "linf_255", 0, eps)
            for field in ("target_hamming_before", "target_hamming_after"):
                integer(row[field], field, 0, 64 if arm == ADJ else 128)

            def validate_sidecar(sidecar):
                match(sidecar["png_sha256"], row["adversarial_sha256"], "png_sha256")
                provenance = sidecar["provenance"]
                match_uid(provenance["source_uid"], row["source_uid"], "source_uid")
                for field in ("block_id", "pos", "dataset", "release_sha256", "imprint_sha256"):
                    match(provenance[field], row[field], field)
                match(provenance["pgd_config_sha256"], obj["pgd_config_sha256"], "pgd_config_sha256")
                match(provenance["eps_255"], eps, "eps_255")
                check(is_sha(provenance["target_sha256"]), "target_sha256", "Invalid target digest")

            audit.json("C2_cache", adv.with_suffix(".json"), validate_sidecar)

        if not valid_header and not all(k in obj for k in ("tau_pc_ham", "tau_pc_cos", "pgd_config_sha256")):
            continue
        panel_summary = {}
        for field, names in (("genuine_pc_audit", PC_CONDITIONS), ("eps", tuple(map(str, C2_BUDGETS)))):
            def validate_members():
                match(set(obj[field]), set(names), field, "accounting")
            audit.attempt("C2_report", path, validate_members)
            panel_summary[field] = {}
            for name in names:
                verify_inputs = (lambda row: verify_pgd_inputs(row, int(name))) if field == "eps" else None
                value = audit.attempt(f"C2_{field}_{name}", path, lambda: validate_pc_panel(
                    audit, path, obj[field][name], scheduled, expected, obj["tau_pc_ham"], obj["tau_pc_cos"], arm,
                    verify_inputs,
                ))
                if value is not None:
                    panel_summary[field][name] = value
        panels[arm] = panel_summary
    return {"pc_calibration": cal, "arms": panels}


def summarize_fidelity(fidelity, arm):
    result = {}
    for stratum in STRATA:
        rows = [row for bid in BLOCKS for row in fidelity[(arm, bid, stratum)]]
        result[stratum] = {
            tag: {
                "n": len(rows), **{f"{metric}_mean": sum(r[f"{metric}_{tag}"] for r in rows) / len(rows)
                                    for metric in FID_METRICS},
                "by_dataset": {
                    dataset: {
                        "n": len(group), **{f"{metric}_mean": sum(r[f"{metric}_{tag}"] for r in group) / len(group)
                                            for metric in FID_METRICS},
                    }
                    for dataset in ("COCO", "SDP") if (group := [r for r in rows if r["dataset"] == dataset])
                },
            }
            for tag in TAGS
        }
    return result


def summarize_arms(rows, prep, fidelity):
    result = {}
    for arm in ARM_CONFIG:
        prep_rows = [row for b in BLOCKS for row in prep[(arm, b)]]
        native = arm.startswith("native_gspp")
        result[arm] = arm_summary = {
            "prep_summary": {
                "n": len(prep_rows),
                **{f"{k}_mean": sum(r[k] for r in prep_rows) / len(prep_rows) for k in
                   ("cos_z", "energy_l2_sq", "ll_leak_frac", "lpips_p12", "sscd_p12")},
                "energy_l2_sq_std": float(np.std([r["energy_l2_sq"] for r in prep_rows])),
                "fallback_count": sum(r["fallback"] for r in prep_rows),
            },
            "aggregates": {},
        }
        if arm in IMPRINT_ARMS:
            arm_summary["imprint_fidelity"] = summarize_fidelity(fidelity, arm)
        for (candidate, cond, track), ledger_rows in rows.items():
            if candidate != arm:
                continue
            area = "imprint" if "_imprint_s" in cond else "core"
            method = "plain" if track == PLAIN else "vae100"
            fields = [("bare_gspp_sign", "bare_gspp_verdict", None)]
            fields.extend((f"registry_{op.removeprefix('reg_')}", "verdicts_registry", op) for op in sorted(REG_OPS))
            if not native:
                fields.extend((op, "verdicts_primary", op) for op in sorted(MATCH_OPS))
                fields.extend((f"sym_{op}", "verdicts_sym", op) for op in sorted(MATCH_OPS))
            if arm == APP_D:
                fields.append(("appD_aux_t995", "verdicts_primary", "t995_aux"))
            for name, verdict_field, op in fields:
                bucket = arm_summary.setdefault(f"{area}_{method}_{name}", {})
                bucket[cond] = summarize_rows(ledger_rows, verdict_field, op)
        for suite, conditions in (("tripwire5", TRIPWIRE_5), ("dist9", DIST_9)):
            ops = ("bare_gspp_sign", "registry_q99", "registry_q999") if native else ("t94", "sym_t94")
            for op in ops:
                bucket = arm_summary[f"core_plain_{op}"]
                arm_summary["aggregates"][f"{suite}_plain_{op}_accept"] = sum(
                    bucket[c]["accept_rate"] for c in conditions
                ) / len(conditions)
    return result


PAIRED_SPECS = (
    (ADJ, APP_D, "clean", VAE), (ADJ, APP_D, "clean", PLAIN),
    (ADJ, APP_D, "sibling_imprint_s150", VAE), (ADJ, APP_D, "sibling_imprint_s150", PLAIN),
    (ADJ, APP_D, "sibling_imprint_s151", PLAIN), (ADJ, APP_D, "cross_imprint_s150", VAE),
    (ADJ, APP_D, "cross_imprint_s150", PLAIN), (ADJ, FAR, "clean", PLAIN),
    (ADJ, FAR, "sibling_imprint_s150", PLAIN), (DCT, APP_D, "sibling_imprint_s150", VAE),
    (DCT, APP_D, "sibling_imprint_s150", PLAIN), (ADJ, FULL, "sibling_imprint_s150", PLAIN),
)


def exact_block_sign_test(by_block):
    diffs = [block["diff_a_minus_b"] for block in by_block.values()]
    n_pos, n_neg = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
    n = n_pos + n_neg
    return {
        "positive_blocks": n_pos, "negative_blocks": n_neg, "tied_blocks": len(diffs) - n,
        "two_sided_p": min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n_pos, n_neg) + 1)) / 2**n),
        "minimum_attainable_two_sided_p": min(1.0, 2.0 / 2**n),
    }


def paired_tests(audit, path, rows, sources):
    tests = {}
    for a, b, cond, track in PAIRED_SPECS:
        label = f"{a}__vs__{b}__{cond}__{track}"
        try:
            expected_pos = (set(IMPRINT_ARMS[a]) & set(IMPRINT_ARMS[b])
                            if "_imprint_s" in cond else set(ALL_POS))
            left, right = join_paired_rows(rows[(a, cond, track)], rows[(b, cond, track)],
                                           expected_n=len(expected_pos) * 5)
            identities = {(r["block_id"], r["source_uid"]) for r in left}
            match(identities, {(bid, sources[bid][pos][0]) for bid in BLOCKS for pos in expected_pos},
                  label, "pairing")
            x = np.array([r["verdicts_primary"]["t94"] == "Watermarked" for r in left], dtype=np.int8)
            y = np.array([r["verdicts_primary"]["t94"] == "Watermarked" for r in right], dtype=np.int8)
            bids = np.array([r["block_id"] for r in left])
            values = paired_diff_bootstrap_ci(x, y, bids)
            values["block_sign_test"] = exact_block_sign_test(values["by_block"])
            datasets = np.array([r["dataset"] for r in left])
            values["by_dataset"] = {
                ds: {
                    "n": int(mask.sum()), "mean_a": float(x[mask].mean()), "mean_b": float(y[mask].mean()),
                    "diff_a_minus_b": float((x[mask] - y[mask]).mean()),
                    "a1_b0": int(((x[mask] == 1) & (y[mask] == 0)).sum()),
                    "a0_b1": int(((x[mask] == 0) & (y[mask] == 1)).sum()),
                } for ds in ("COCO", "SDP") if (mask := datasets == ds).any()
            }
            tests[label] = values
        except Exception as exc:
            audit.record("primary_pairing", path, "pairing", label, f"{type(exc).__name__}: {exc}")
    return tests


def primary_decision(tests):
    prefix = f"{ADJ}__vs__{APP_D}"
    contrast = f"{prefix}__sibling_imprint_s150__{VAE}"
    sibling = tests[contrast]
    clean_v = tests[f"{prefix}__clean__{VAE}"]
    clean_p = tests[f"{prefix}__clean__{PLAIN}"]
    return {
        "status": "EVALUATED",
        "primary_contrast": contrast,
        "sibling_accept_adjswap": sibling["mean_a"],
        "sibling_accept_tripwire_appD": sibling["mean_b"],
        "sibling_diff_adjswap_minus_appD": sibling["diff_a_minus_b"],
        "sibling_diff_ci95": [sibling["ci95_lo"], sibling["ci95_hi"]],
        "sibling_superiority_pass": bool(sibling["ci95_hi"] < 0.0),
        "clean_vae100_diff": clean_v["diff_a_minus_b"],
        "clean_vae100_ci95": [clean_v["ci95_lo"], clean_v["ci95_hi"]],
        "clean_vae100_noninferiority_minus5pp_pass": bool(clean_v["ci95_lo"] > -0.05),
        "clean_plain_diff": clean_p["diff_a_minus_b"],
        "clean_plain_ci95": [clean_p["ci95_lo"], clean_p["ci95_hi"]],
        "clean_plain_noninferiority_minus5pp_pass": bool(clean_p["ci95_lo"] > -0.05),
        "expected_row_audit_clean": True, "provenance_audit_clean": True, "all_gates_clean": True,
    }


def reconcile(c1_dir, manifest_path, protocol_path, *, logs_dir, c2_dir, c3_path, scope,
              frozen_dir=FROZEN_DIR, protocol_sha256=None):
    if scope not in ("full", "c1-c3"):
        raise ValueError("Expected scope full or c1-c3")
    audit = Audit()
    report = {
        "status": "BLOCKED_BY_AUDIT", "scope": scope,
        "required_stages": ["C1", "C2", "C3"] if scope == "full" else ["C1", "C3"],
        "diagnostics": audit.issues,
        "primary_endpoint_decision": {"status": "BLOCKED_BY_AUDIT"},
        "metadata": {
            "bootstrap": "Paired prompt bootstrap intervals are conditional on the five observed independent confirmation keys.",
            "key_block_sign_test": "Exact two-sided binomial sign test on nonzero key-block differences. Tied blocks are omitted.",
            "minimum_two_sided_sign_p_with_five_nonzero_blocks": 0.0625,
            "operating_points": {
                "t94": "94% target unconditional clean acceptance on cal50",
                "t90": "90% target unconditional clean acceptance on cal50",
                "appD_aux_t995": "Appendix D auxiliary 99.5% target, applied to the primary scorer",
                "registry_q99": "Decoded-index registry at the 99th off-diagonal percentile",
                "registry_q999": "Decoded-index registry at the 99.9th off-diagonal percentile",
                "bare_gspp_sign": "GS++ sign-layer-only detection",
            },
        },
    }
    for marker in ("GPU2_ALL_DONE", "GPU3_ALL_DONE"):
        path = logs_dir / marker
        if not path.is_file():
            audit.record("seal", path, "missing_file", marker, "Completion marker is required before reading confirmation ledgers")
    if audit.issues:
        return report

    cal_name, cohort_name, aux_name = (
        "cal50_frozen_thresholds.json", "expected_imprint_cohort.json", "tripwire_appD_aux_fit.json",
    )
    cal_path = c1_dir / cal_name
    cohort_path = c1_dir / "confirm100" / cohort_name
    aux_path = c1_dir / "tripwire_aux_fit" / aux_name
    frozen = {
        field: audit.attempt("frozen_inputs", path, lambda: audit.digest(path))
        for field, path in (("cal_sha256", cal_path), ("cohort_sha256", cohort_path), ("aux_fit_sha256", aux_path),
                            ("manifest_sha256", manifest_path), ("protocol_sha256", protocol_path))
    }
    for name, field, path in ((cal_name, "cal_sha256", cal_path), (cohort_name, "cohort_sha256", cohort_path),
                              (aux_name, "aux_fit_sha256", aux_path)):
        anchor = frozen_dir / name
        digest = audit.attempt("frozen_inputs", anchor, lambda: audit.digest(anchor))
        if digest is not None and frozen[field] is not None and digest != frozen[field]:
            audit.record("frozen_inputs", path, "provenance", field, f"Digest differs from the archived freeze: {digest}")
    if protocol_sha256 is not None and protocol_sha256 != frozen["protocol_sha256"]:
        audit.record("frozen_inputs", protocol_path, "provenance", "protocol_sha256",
                     "Digest differs from the supplied protocol pin")
    report.update(frozen)
    if audit.issues:
        return report

    manifest = audit.json("frozen_inputs", manifest_path)
    protocol = audit.json("frozen_inputs", protocol_path)
    if manifest is None or protocol is None:
        return report
    sources = audit.attempt("frozen_inputs", protocol_path, lambda: expected_sources(manifest, protocol))
    audit.json("frozen_inputs", cal_path, lambda value: validate_calibration(value, manifest, frozen))

    def validate_aux(obj):
        match(obj["manifest_sha256"], frozen["manifest_sha256"], "manifest_sha256")
        match(len(obj["p_j"]), 128, "p_j", "schema")
        for rate in obj["p_j"]:
            number(rate, "p_j", 0.001, 0.499)
        return obj

    audit.json("frozen_inputs", aux_path, validate_aux)

    def validate_cohort(obj):
        match(obj, expected_cohort(frozen["manifest_sha256"], frozen["cal_sha256"]), "frozen Imprint cohort")
        return obj

    cohort = audit.json("frozen_inputs", cohort_path, validate_cohort)
    if audit.issues:
        return report

    keys = {}
    for bid in BLOCKS:
        path = c1_dir / f"keys/confirm_block_{bid}.pkl"
        value = audit.attempt("C1_keys", path, lambda: audit.digest(path))
        if value is not None:
            keys[str(bid)] = value
    if len(set(keys.values())) != len(keys):
        audit.record("C1_keys", c1_dir / "keys", "provenance", "key_sha256", "Duplicate confirmation key digest")

    rows, prep, fidelity = audit_c1(audit, c1_dir, sources, frozen, keys)
    null = audit.json("C3_report", c3_path, lambda obj: audit_c3(obj, manifest, frozen, keys))
    c2 = audit_c2(audit, c2_dir, c1_dir, sources, frozen, keys) if scope == "full" else None
    if audit.issues:
        return report

    tests = paired_tests(audit, c1_dir / "confirm100", rows, sources)
    if audit.issues:
        return report
    arm_summaries = audit.attempt("C1_accounting", c1_dir, lambda: summarize_arms(rows, prep, fidelity))
    if audit.issues:
        return report
    report.update(
        status="AUDIT_PASSED", cohort_manifest=cohort, arms=arm_summaries, paired_tests=tests,
        stage_c3=null, primary_endpoint_decision=primary_decision(tests),
    )
    if scope == "full":
        report["stage_c2"] = c2
    return report


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                                encoding="utf-8", delete=False) as stream:
            tmp = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", help="Trusted SHA-256 of the frozen protocol, when available")
    parser.add_argument("--frozen-dir", type=Path, default=FROZEN_DIR, help="Directory containing the three archived freeze artifacts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", choices=("full", "c1-c3"), default="full",
                        help="full requires C1, C2 and C3; c1-c3 requires C1 and C3")
    parser.add_argument("--logs-dir", type=Path)
    parser.add_argument("--c2-dir", type=Path)
    parser.add_argument("--c3-json", type=Path)
    args = parser.parse_args(argv)
    root = args.c1_dir.parent
    report = reconcile(
        args.c1_dir, args.manifest, args.protocol, scope=args.scope, protocol_sha256=args.protocol_sha256,
        frozen_dir=args.frozen_dir,
        logs_dir=args.logs_dir or root / "logs", c2_dir=args.c2_dir or root / "stageC2_pgd_pc",
        c3_path=args.c3_json or root / "stageC3_null2000/null2000_rgb_audit.json",
    )
    write_report(args.out, report)
    print(f"{report['status']} | diagnostics={len(report['diagnostics'])} | {args.out}")
    return 0 if report["status"] == "AUDIT_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
