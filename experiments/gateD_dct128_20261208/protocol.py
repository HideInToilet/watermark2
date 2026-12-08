"""Gate D decisions and fail-closed confirmation input contract."""

from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

_here = Path(__file__).resolve().parent
_shared = _here / "gatec_compat" if (_here / "gatec_compat").is_dir() else _here.parent / "gateC_confirm_20261203"
sys.path.insert(0, str(_shared))
from summarize_gateC import exact_block_sign_test, is_sha, paired_diff_bootstrap_ci, reject_duplicate_keys, validate_id

ARMS = ("dct_tail_r24_2048_128", "tripwire_appD_dinov2_128")
TRACKS = ("plain_ddim50", "vae100_ddim50")
POINTS = ("cal64_94", "matched92")
ENDPOINTS = ("clean", "sibling_imprint_s150", "cross_imprint_s150")
BUDGETS = (2, 4, 8, 12)
PC_CONDITIONS = ("clean", "jpeg70", "blur3")
BLOCKS = 8
BLOCK_SIZE = 16
BLOCKS_BY_GPU = {2: (0, 2, 4, 6), 3: (1, 3, 5, 7)}


def absolute_clean_points(by_arm):
    """Freeze per-track thresholds from 64 clean scores after PC eligibility."""
    if set(by_arm) != set(ARMS):
        raise ValueError("Calibration requires both Gate D arms")
    thresholds = {}
    for arm in ARMS:
        scores = by_arm[arm]
        if len(scores) != 64 or any(s is not None and (type(s) not in (float, int) or not math.isfinite(s))
                                    for s in scores):
            raise ValueError("Expected 64 finite scores or ineligible rows per arm")
        finite = sorted((s for s in scores if s is not None), reverse=True)
        attainable = {i: s for i, s in enumerate(finite, 1) if i == len(finite) or finite[i] < s}
        if len(finite) < 61:
            raise ValueError(f"94% absolute clean operating point infeasible for {arm}")
        thresholds[arm] = attainable
    common = min((n for n in thresholds[ARMS[0]].keys() & thresholds[ARMS[1]].keys() if n >= 59), default=None)
    if common is None:
        raise ValueError("No common absolute clean acceptance at or above 59/64")
    result = {}
    for arm, attainable in thresholds.items():
        count94 = min(n for n in attainable if n >= 61)
        result[arm] = {point: {"threshold": attainable[n], "accepted": n, "n": 64}
                       for point, n in zip(POINTS, (count94, common))}
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=reject_duplicate_keys)


def completion_markers(root):
    return [root / "logs" / f"GPU{i}_ALL_DONE" for i in BLOCKS_BY_GPU]


def validate_calibration(cal, manifest_sha):
    points = cal["operating_points"]
    if cal["manifest_sha256"] != manifest_sha or set(points) != set(TRACKS):
        raise ValueError("Calibration must bind the confirmation manifest and both tracks")
    for track in TRACKS:
        if set(points[track]) != set(ARMS):
            raise ValueError(f"Calibration must include both arms on {track}")
        matched = []
        for arm in ARMS:
            entries = points[track][arm]
            if set(entries) != set(POINTS):
                raise ValueError(f"Calibration must include both operating points on {track} for {arm}")
            for point, minimum in zip(POINTS, (61, 59)):
                entry = entries[point]
                accepted, threshold, n = (entry[k] for k in ("accepted", "threshold", "n"))
                if (type(n) is not int or n != 64 or type(accepted) is not int or not minimum <= accepted <= n
                        or type(threshold) not in (float, int) or not math.isfinite(threshold)):
                    raise ValueError(f"Invalid calibration operating point {track}/{arm}/{point}")
            matched.append(entries["matched92"]["accepted"])
        if matched[0] != matched[1]:
            raise ValueError(f"Absolute matched-clean counts differ on {track}")


def reconcile(root, frozen, manifest_sha, calibration_sha, key_digests):
    """Read confirmation ledgers only after all four marker files pass custody checks."""
    root = Path(root)
    markers = completion_markers(root)
    if not all(path.is_file() for path in markers):
        return {"status": "STILL_SEALED"}
    try:
        rows = frozen["cohorts"]["confirm128"]
        if (len(rows) != BLOCKS * BLOCK_SIZE or any(type(r["uid"]) is not int or r["uid"] < 0 for r in rows)
                or len({r["uid"] for r in rows}) != len(rows) or any(r["dataset"] != "COCO" for r in rows)):
            raise ValueError("Invalid frozen confirmation identities")
        for bid, block in enumerate(frozen["confirm_blocks"]):
            start = bid * BLOCK_SIZE
            if (type(block["block_id"]) is not int or block["block_id"] != bid
                    or any(type(uid) is not int for uid in block["uids"])
                    or block["uids"] != [r["uid"] for r in rows[start:start + BLOCK_SIZE]]):
                raise ValueError(f"Invalid frozen key block {bid}")
        if len(frozen["confirm_blocks"]) != BLOCKS:
            raise ValueError("Expected eight frozen key blocks")
        cover_ids = [r["uid"] for r in frozen["cohorts"]["confirm128_covers"]]
        if (len(cover_ids) != len(rows) or any(type(uid) is not int or uid < 0 for uid in cover_ids)
                or len(set(cover_ids)) != len(rows) or set(cover_ids) & {r["uid"] for r in rows}):
            raise ValueError("Invalid frozen cross-cover identities")
        if (not isinstance(key_digests, dict) or set(key_digests) != set(map(str, range(BLOCKS)))
                or not all(is_sha(h) for h in (*key_digests.values(), manifest_sha, calibration_sha))
                or len(set(key_digests.values())) != BLOCKS):
            raise ValueError("Invalid confirmation provenance pins")
        pins = {"manifest_sha256": manifest_sha, "calibration_sha256": calibration_sha}
        ledgers = {}
        for gpu, marker in zip(BLOCKS_BY_GPU, markers):
            doc = read(marker)
            blocks = doc["blocks"]
            if (type(doc["gpu_slot"]) is not int or doc["gpu_slot"] != gpu or doc["provenance"] != pins
                    or not isinstance(blocks, dict) or set(blocks) != set(map(str, BLOCKS_BY_GPU[gpu]))
                    or not all(is_sha(h) for h in blocks.values())):
                raise ValueError(f"Invalid completion provenance for GPU {gpu}")
            ledgers.update(blocks)
        expected_conditions = set(product(ARMS, TRACKS, POINTS, ENDPOINTS))
        expected_pc = set(product(ARMS, ("pgd_2", "pgd_4", "pgd_8", "pgd_12", *PC_CONDITIONS)))
        series = {key: [] for key in expected_conditions}
        pc_series = {key: [] for key in expected_pc}
        for bid in range(BLOCKS):
            start = bid * BLOCK_SIZE
            expected = {pos: (r["uid"], r["dataset"]) for pos, r in enumerate(rows[start:start + BLOCK_SIZE])}
            raw = (root / f"block_{bid}.json").read_bytes()
            if sha256(raw).hexdigest() != ledgers[str(bid)]:
                raise ValueError(f"Block {bid} ledger digest mismatch")
            doc = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
            if doc["provenance"] != {**pins, "key_sha256": key_digests[str(bid)]}:
                raise ValueError(f"Block {bid} key or cohort mismatch")
            seen = set()
            for panel, pc, schedule in ((doc["rows"], False, expected_conditions), (doc["pc_rows"], True, expected_pc)):
                for row in panel:
                    pos = row["pos"]
                    if type(pos) is not int or pos not in expected:
                        raise ValueError(f"Unexpected block {bid} position {pos!r}")
                    validate_id(row, bid, pos, expected)
                    key = ((row["arm"], row["condition"]) if pc else
                           (row["arm"], row["track"], row["point"], row["condition"]))
                    if (key not in schedule or (pc, key, pos) in seen
                            or any(type(row[k]) is not bool for k in ("pre_pc_accept", "post_pc_accept", "pc_flag"))
                            or row["post_pc_accept"] != (row["pre_pc_accept"] and not row["pc_flag"])):
                        raise ValueError(f"Invalid or duplicate outcome in block {bid}: {key}, {pos}")
                    if row["condition"].startswith(("cross_imprint", "pgd_")):
                        supplied = row["cover_uid"]
                        if type(supplied) is not int or supplied != cover_ids[start + pos]:
                            raise ValueError(f"Mismatched cross cover in block {bid}, position {pos}")
                    seen.add((pc, key, pos))
                    if not pc:
                        series[key].append((bid, pos, row["post_pc_accept"]))
                    else:
                        pc_series[key].append(row)
            if len(seen) != BLOCK_SIZE * (len(expected_conditions) + len(expected_pc)):
                raise ValueError(f"Incomplete outcome matrix in block {bid}")
        contrasts = {}
        for track, point, condition in product(TRACKS, POINTS, ENDPOINTS):
            values = [np.array([int(x[2]) for x in sorted(series[(a, track, point, condition)])]) for a in ARMS]
            stat = paired_diff_bootstrap_ci(*values, np.repeat(np.arange(BLOCKS), BLOCK_SIZE))
            sign = exact_block_sign_test(stat["by_block"])
            if condition == "clean":
                passed = stat["ci95_lo"] >= -0.05
            elif condition.startswith("sibling"):
                passed = stat["ci95_hi"] < 0 and sign["two_sided_p"] < 0.05
            else:
                passed = stat["ci95_hi"] <= 0.05
            contrasts[f"{track}/{point}/{condition}"] = {**stat, "block_sign_test": sign, "pass": bool(passed)}
        pc_totals = {f"{arm}/{cond}": {"n": len(group), **{key: sum(r[key] for r in group)
                     for key in ("pre_pc_accept", "post_pc_accept", "pc_flag")}}
                     for (arm, cond), group in sorted(pc_series.items())}
        return {"status": "AUDIT_PASSED", "contrasts": contrasts, "pc_totals": pc_totals,
                "primary_pass": all(v["pass"] for k, v in contrasts.items() if "/matched92/" in k)}
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"status": "BLOCKED_BY_AUDIT", "diagnostic": str(exc)}


def reconcile_pinned_files(root, manifest, manifest_sha, calibration, calibration_sha, keys, keys_sha):
    """Verify the three frozen input files against out-of-band SHA-256 pins."""
    if not all(path.is_file() for path in completion_markers(Path(root))):
        return {"status": "STILL_SEALED"}
    try:
        inputs = []
        for label, path, expected in (("manifest", manifest, manifest_sha), ("calibration", calibration, calibration_sha),
                                      ("key digests", keys, keys_sha)):
            raw = Path(path).read_bytes()
            if sha256(raw).hexdigest() != expected:
                raise ValueError(f"Frozen {label} SHA-256 mismatch")
            inputs.append(json.loads(raw, object_pairs_hook=reject_duplicate_keys))
        frozen, cal, key_digests = inputs
        validate_calibration(cal, manifest_sha)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        return {"status": "BLOCKED_BY_AUDIT", "diagnostic": str(exc)}
    return reconcile(root, frozen, manifest_sha, calibration_sha, key_digests)


if __name__ == "__main__":
    raise SystemExit("Use reconcile.py for the complete Gate D audit.")
