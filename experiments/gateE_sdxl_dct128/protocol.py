"""Frozen SDXL P2-A schedule, score contracts and calibration rules."""

import json
import math
from pathlib import Path
import re

import numpy as np

from ..gateC_confirm_20261203.post_gateC_prep.sdxl_layout_check import (
    DCT_TAIL_FRAC, SDXL_LAYOUT, sdxl_gspp_layout,
)
from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256
from tools.repo_policy.policy import BASELINE_PINS, BLIND_VERIFIER_POLICY


BARE, APPD, DCT = ARMS = ("sdxl_bare_gspp", "sdxl_tripwire_appD", "sdxl_dct_tail_128")
DISTORTIONS = ("jpeg70", "jpeg25", "blur3", "resize05", "erasing25")
IMPRINT_STRATA = ("sibling_imprint", "cross_imprint")
IMPRINT_UPDATES = (150, 151)
BENIGN_CONDITIONS = ("clean", *DISTORTIONS, "regen06")
SCRUB_CONDITIONS = ("scrub_mag_full", "scrub_mag_shell_r48")
CORE_CONDITIONS = (*BENIGN_CONDITIONS, "reprompt", *SCRUB_CONDITIONS)
IMPRINT_CONDITIONS = tuple(f"{stratum}_{step}" for stratum in IMPRINT_STRATA for step in IMPRINT_UPDATES)
CONDITIONS = (*CORE_CONDITIONS, *IMPRINT_CONDITIONS)
SPLITS = {"cal24": 24, "aux_pc_100": 100, "aux_appd_64": 64, "confirm32": 32, "cross_covers32": 32,
          "reprompt32": 32, "null200": 200, "smoke2": 2, "smoke_covers2": 2}
BLOCKS, BLOCK_SIZE = 4, 8
CONFIRM_CORE, CONFIRM_IMPRINT = "confirm-core", "confirm-imprint"
INNER_CHECKPOINT_MODES = ("on", "off")
KEY_NAMES = ("cal24", "aux_appd_64", "smoke2", *(f"block_{b}" for b in range(BLOCKS)))
SELECTION = "gateE-sdxl-base-1.0-p2a-v2.1"
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_REV = "462165984030d82259a11f4367a4eed129e94a7b"
Q128_SHA = "9e72ef6719ac3ce02e6ed03445f62e512e2d24083f280c54a8c71a5c69ec321e"
GATE_D_SHA = "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98"
RAW_MATCH_MIN = sdxl_gspp_layout()["proposed_raw_match_min"]
RESOLUTION, STEPS, GUIDANCE = 1024, 50, 7.5
PC_STEPS, PC_STRENGTH, PC_QUANTILE = 200, 0.05, 0.99
REGEN_STRENGTH = 0.06
CAL_MIN, CAL_SECONDARY_MIN = 22, 23
DRIFTS = {APPD: ("ham_bits",), DCT: ("ham_bits", "cos_drift")}
SMOKE_UPDATES = 2
VERDICTS = BLIND_VERIFIER_POLICY.valid_verdicts
REF_THRESHOLD = BLIND_VERIFIER_POLICY.ref_z1_threshold
REF_FIELD = {APPD: "Z1_all", DCT: "Z1_shell"}
REF_FIELDS = ("Z1_all", "Z1_shell")
SEMANTIC_FORGERY = BASELINE_PINS["semantic-forgery"].commit
PREREGISTRATION = {
    "schema": 3, "selection": SELECTION, "model": MODEL_ID, "revision": MODEL_REV,
    "resolution": RESOLUTION, "layout": {"shape": list(SDXL_LAYOUT.shape),
        "gspp_half": SDXL_LAYOUT.gspp_half, "raw_match_min": RAW_MATCH_MIN,
        "dct_slots": SDXL_LAYOUT.dct_slots, "dct_radius_min": SDXL_LAYOUT.dct_radius_min,
        "dct_tail_frac": DCT_TAIL_FRAC},
    "arms": list(ARMS), "conditions": list(CONDITIONS), "splits": SPLITS,
    "blocks": BLOCKS, "block_size": BLOCK_SIZE, "q128_sha256": Q128_SHA,
    "semantic_bits": 128, "appd_payload": "first 128 released DINOv2/SemBind bits, weighted LLR",
    "dct_payload": "Q128 SSCD, asymmetric cosine", "ecc": "Gate C Polar SCL8 + CRC24C",
    "generation": {"scheduler": "DPMSolverMultistepScheduler", "solver_order": 1,
                   "steps": STEPS, "guidance": GUIDANCE},
    "inversion": {"scheduler": "DDIMInverseScheduler", "steps": STEPS, "prompt": "", "guidance": 1.0},
    "regen06": {"strength": REGEN_STRENGTH, "steps": STEPS, "prompt": "", "guidance": 1.0},
    "pc": {"quantile": PC_QUANTILE, "method": "linear", "steps": PC_STEPS, "strength": PC_STRENGTH,
           "fit": "aux_pc_100 unwatermarked native SDXL generations", "apply": "semantic arms only", "comparison": ">"},
    "reference_veto": {"threshold": REF_THRESHOLD, "fields": REF_FIELD,
                       "dct_shell": "r >= 48 excluding all 8192 active slots"},
    "benign_ffr_conditions": list(BENIGN_CONDITIONS),
    "calibration": {"primary": "matched92", "min_accepted": CAL_MIN, "n": SPLITS["cal24"],
                    "secondary_min_accepted": CAL_SECONDARY_MIN, "secondary_required": False,
                    "rule": "Nth eligible score per semantic arm, inclusive ties, fail if primary infeasible",
                    "appd_weights_fit": "paired SDXL draft/release on aux_appd_64"},
    "reprompt": {"revision": SEMANTIC_FORGERY, "adapter": "DDIM50 single candidate, frozen disjoint COCO target"},
    "imprint": {"revision": SEMANTIC_FORGERY, "optimizer": "Adam", "lr": 0.01,
                "updates": list(IMPRINT_UPDATES), "strata": list(IMPRINT_STRATA),
                "smoke_updates": SMOKE_UPDATES},
    "null": {"n": 200, "kind": "independent natural COCO RGB", "key_trials_per_image": BLOCKS,
             "pc_drift": "report separately, never fit on natural images"},
    "inference": {"bootstrap_draws": 10000, "bootstrap_seed": 20261209, "cluster": "key block",
                  "sample_paired_test": "exact McNemar", "block_sign_min_two_sided_p": 0.125},
}
PROTOCOL_SHA = config_sha256(PREREGISTRATION)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_per_block(per_block):
    require(type(per_block) is int and 1 <= per_block <= BLOCK_SIZE, "Imprint samples per block must be in 1–8")


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_keys,
                      parse_constant=lambda value: require(False, f"Invalid JSON number: {value}"))


def unique_keys(items):
    result = dict(items)
    require(len(result) == len(items), "Duplicate JSON key")
    return result


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_weights(values):
    require(isinstance(values, list) and len(values) == 128 and all(
        finite(x) and .001 <= x <= .499 for x in values), "Invalid Appendix D bit weights")


def validate_drift(arm, values, *, cutoff=False):
    require(isinstance(values, dict) and set(values) == set(DRIFTS[arm]), f"Missing {arm} PC measures")
    ham = values["ham_bits"]
    require(finite(ham) and 0 <= ham <= 128 and (cutoff or type(ham) is int), "Invalid PC Hamming drift")
    if arm == DCT:
        cos = values["cos_drift"]
        require(finite(cos) and -1e-12 <= cos <= 2 + 1e-12, "Invalid PC cosine drift")


def pc_flag(arm, drift, cutoffs):
    validate_drift(arm, drift)
    validate_drift(arm, cutoffs, cutoff=True)
    return any(drift[field] > cutoffs[field] for field in DRIFTS[arm])


def validate_score(arm, result):
    require(set(result) == {"raw_matches", "index_hat", "score", "drift", *REF_FIELDS}, "Invalid score fields")
    raw, index, score, drift = (result[name] for name in ("raw_matches", "index_hat", "score", "drift"))
    require(type(raw) is int and 0 <= raw <= SDXL_LAYOUT.gspp_half, "Invalid GS++ raw matches")
    require((index is None and raw < RAW_MATCH_MIN) or (type(index) is int and 0 <= index < 2**32
            and raw >= RAW_MATCH_MIN), "GS++ decision and decoded index disagree")
    require(score is None or (index is not None and finite(score)), "Invalid semantic score")
    if arm == BARE or index is None:
        require(all(result[k] is None for k in ("score", "drift", *REF_FIELDS)),
                "Unexpected content values without a semantic candidate")
    else:
        require(finite(result["Z1_all"]) and (finite(result["Z1_shell"]) if arm == DCT
                else result["Z1_shell"] is None), "Invalid reference-field statistics")
        if drift is not None:
            validate_drift(arm, drift)
        require(score is None or drift is not None, "A semantic score requires observed PC drift")
    if arm == DCT and score is not None:
        require(-1 - 1e-12 <= score <= 1 + 1e-12, "Invalid SSCD cosine score")


def reference_veto(arm, result):
    return arm in REF_FIELD and result["index_hat"] is not None and result[REF_FIELD[arm]] < REF_THRESHOLD


def freeze_calibration(clean, aux, weights, provenance):
    """Fit thresholds from complete paired clean and independent auxiliary rows."""
    validate_weights(weights)
    require(set(clean) == set(ARMS) and set(aux) == set(DRIFTS), "Incomplete calibration arms")
    n = SPLITS["cal24"]
    pc, operating, secondary = {}, {}, {}
    for arm, rows in clean.items():
        require(len(rows) == n, f"Expected {n} clean SDXL calibration rows per arm")
        for row in rows:
            if row is not None:
                validate_score(arm, row)
    for arm, rows in aux.items():
        require(len(rows) == SPLITS["aux_pc_100"], "Expected 100 independent auxiliary PC rows per semantic arm")
        for row in rows:
            validate_drift(arm, row)
        pc[arm] = {field: float(np.quantile([r[field] for r in rows], PC_QUANTILE, method="linear"))
                   for field in DRIFTS[arm]}
        scores = sorted((r["score"] for r in clean[arm] if r is not None and r["score"] is not None
                         and not reference_veto(arm, r) and not pc_flag(arm, r["drift"], pc[arm])), reverse=True)
        require(len(scores) >= CAL_MIN, f"{arm}: matched92 ({CAL_MIN}/{n}) infeasible ({len(scores)} eligible)")
        operating[arm] = eligible_point(scores, CAL_MIN)
        secondary[arm] = eligible_point(scores, CAL_SECONDARY_MIN)
    operating[BARE] = {"threshold": RAW_MATCH_MIN,
                       "accepted": sum(r is not None and r["index_hat"] is not None for r in clean[BARE])}
    accounting = {arm: {"n": n, "failed": sum(r is None for r in rows),
                        "reference_veto": sum(r is not None and reference_veto(arm, r) for r in rows)}
                  for arm, rows in clean.items()}
    return {"provenance": provenance, "n": n, "weights": weights, "pc": pc, "operating": operating,
            "operating_secondary": secondary, "accounting": accounting,
            "auxiliary_counts": {name: SPLITS[name] for name in ("aux_pc_100", "aux_appd_64")}}


def eligible_point(scores, minimum):
    if len(scores) < minimum:
        return None
    threshold = scores[minimum - 1]
    return {"threshold": threshold, "accepted": sum(s >= threshold for s in scores)}


def validate_calibration(cal, provenance):
    n = SPLITS["cal24"]
    require(cal["provenance"] == provenance and type(cal["n"]) is int and cal["n"] == n,
            "Calibration custody mismatch")
    validate_weights(cal["weights"])
    secondary = cal["operating_secondary"]
    require(set(cal["pc"]) == set(DRIFTS) and set(cal["operating"]) == set(ARMS)
            and set(secondary) == set(DRIFTS), "Incomplete frozen calibration")
    for arm, point in cal["operating"].items():
        threshold, count = point["threshold"], point["accepted"]
        minimum = 0 if arm == BARE else CAL_MIN
        require(finite(threshold) and type(count) is int and minimum <= count <= n, "Invalid calibration point")
        if arm in DRIFTS:
            validate_drift(arm, cal["pc"][arm], cutoff=True)
            optional = secondary[arm]
            if count >= CAL_SECONDARY_MIN:
                require(optional == point, "Tied secondary calibration point must match the primary")
            elif optional is not None:
                require(finite(optional["threshold"]) and optional["threshold"] < threshold
                        and type(optional["accepted"]) is int and CAL_SECONDARY_MIN <= optional["accepted"] <= n,
                        "Invalid secondary calibration point")
    require(cal["operating"][BARE]["threshold"] == RAW_MATCH_MIN, "Bare GS++ raw match threshold changed")


def decision(arm, result, cal):
    if result is None:
        return {"verdict": None, "pre_pc_verdict": None, "pre_pc_accept": False,
                "pc_flag": False, "accepted": False, "reference_veto": False}
    validate_score(arm, result)
    veto = reference_veto(arm, result)
    if result["index_hat"] is None:
        verdict = "Unwatermarked"
    elif arm == BARE:
        verdict = "Watermarked"
    elif veto:
        verdict = "Forged"
    elif result["score"] is None:
        verdict = "Unverified"
    else:
        verdict = "Watermarked" if result["score"] >= cal["operating"][arm]["threshold"] else "Forged"
    flagged = arm in DRIFTS and result["drift"] is not None and pc_flag(arm, result["drift"], cal["pc"][arm])
    pre_pc = verdict == "Watermarked"
    return {"pre_pc_accept": pre_pc, "pc_flag": flagged, "accepted": pre_pc and not flagged,
            "pre_pc_verdict": verdict, "verdict": "Forged" if pre_pc and flagged else verdict,
            "reference_veto": veto}


def require_sha(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"Invalid {label} SHA-256")
