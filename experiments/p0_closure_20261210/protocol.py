"""Frozen matched P0 design and explicit analysis denominators."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
import math

from experiments.gateC_confirm_20261203.stageC2_pgd_pc import post_pc_verdict
from experiments.gateE_sdxl_dct128.protocol import VERDICTS

DCT = "dct_tail_r24_2048_128"
APPD = "tripwire_appD_dinov2_128"
SPATIAL = "spatial_tail_2048_128_sscd"
FULL = "dct_r0_2048_128_sscd"
SHELL_DINO = "dct_r24_2048_128_dinov2"
SHELL_SSCD = "dct_r24_2048_128_sscd"
B1_ARMS = (SPATIAL, FULL, SHELL_DINO, SHELL_SSCD)
B2_GRID = tuple(product((0, 16, 24, 32), (1024, 2048, 4096)))
DIST9 = ("jpeg70", "jpeg25", "blur3", "noise001", "noise005", "median7",
         "resize05", "bright2", "erasing25")
BENIGN = ("clean", *DIST9, "vae_rt", "regen_s06")
SCRUBS = ("scrub_mag_full", "scrub_mag_shell_r24")
GEOMETRY = ("crop85", "crop75", "rotate2", "rotate5", "rotate15", "cropscale75")
REGEN = ("sd15_regen10", "sd15_regen20", "sd15_regen30")
ATTENUATION = ("mild", "moderate")
BUDGETS = (4, 8, 12)
LAMBDAS = (0.5, 2.0)
RELEASE_POLICIES = ("public_q128", "secret_q128")
MANIFEST_SHA = "68e9334ab5c435d99f1d2030392fa5113bb0352366bf5e500c84c5c1296d745c"
SOURCE_PROTOCOL_SHA = "ac2a2bed4a41479adb92a3d1717d970c04e8c9864dc52e1c4202ff8ea7ce38fb"
Q128_SHA = "9e72ef6719ac3ce02e6ed03445f62e512e2d24083f280c54a8c71a5c69ec321e"
# Historical Gate C audit pins are checked by offline tests. Fresh verification uses P0 keys.
FROZEN_KEYS = (
    "375b56102d9fd4541e5698905f88fc9ae716c54b9e29a029e24b81130f58bb9f",
    "00683b792e7e9d08eb94c672ba675a7b2116babb6118c7569217209a391c9b25",
    "d823229a601f673a5a7aa46e7714d275eb15eac0cfe145592bdb3787fc1c6fd2",
    "bb6cd9293bbd4a5db8178d4c304199198480b75be3bf936f743d6759ce42a96c",
    "9869cfa54ed11a841e51df5f8bb306d6126ee8d29a09d08e8004ffceb01474a4",
)
CONTRASTS = {
    "dct_vs_spatial_given_sscd": (FULL, SPATIAL),
    "shell_vs_full_dct_given_sscd": (SHELL_SSCD, FULL),
    "dinov2_vs_sscd_given_dct_shell": (SHELL_DINO, SHELL_SSCD),
}
PROTOCOL = {
    "schema": 2, "generation_scope": "fresh_paired", "a1_positions_per_stratum_per_block": 5,
    "a2_first_blocks": 4, "a2_positions_per_stratum_per_block": 4,
    "b_positions_per_stratum_per_block": 4, "projection": "Q128",
    "cohort_manifest": MANIFEST_SHA, "source_protocol": SOURCE_PROTOCOL_SHA,
    "a1_benign": BENIGN, "a1_scrubs": SCRUBS, "a1_veto": 5.0,
    "a2_budgets_255": BUDGETS, "pgd_steps": 20, "pgd_step_eps_fraction": 0.125,
    "eot_draws": 4, "eot_lambdas": LAMBDAS, "imprint_updates": 150,
    "imprint_inversion_steps": 50, "projection_modes": RELEASE_POLICIES,
    "a3_bands": (0, 16, 24, 32), "a3_variance_floor": .25,
    "a3_variance_ceiling": 6., "a3_baseline": (1.5, 8), "a3_new_bp_iterations": 20,
    "b1_arms": B1_ARMS, "b2_grid": B2_GRID, "b3_geometry": GEOMETRY, "b3_regen": REGEN,
    "cal_target_tpr": .94, "tail_frac": .35, "b3_blur_radii": (1., 3.),
    "b3_attenuation_grid": tuple(i / 16. for i in range(17)),
    "matched_contrasts": CONTRASTS, "channel_feature_interaction_identified": False,
    "missing_crossed_cell": "dct_r0_2048_128_dinov2",
    "spatial_full_payload_anchor": FULL,
    "psnr_max_db": 120.0, "query_input": "RGB PIL, 512x512, bicubic",
    "smoke_cal50_n": 4, "smoke_pc_n": 4, "pc_cal_n": 100,
    "smoke_budget_255": 8, "smoke_lambda": 0.5, "smoke_imprint_updates": 2,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def digest(value):
    return sha256(canonical(value)).hexdigest()


PROTOCOL_SHA = digest(PROTOCOL)


@dataclass(frozen=True)
class Case:
    block: int
    pos: int
    index: int
    uid: int
    upstream_index: int
    dataset: str
    prompt: str

    @property
    def id(self):
        return f"{self.block}-{self.pos}"


def cohorts(manifest, source_protocol):
    sources = source_protocol["sources"]
    splits = manifest["splits"]

    def case(block, pos, index):
        source = sources[index]
        upstream_index = source["unified_source_index"]
        require(source["uid"] == index and type(upstream_index) is int and upstream_index >= 0
                and isinstance(source["prompt"], str) and bool(source["prompt"].strip()),
                f"Invalid frozen source identity at position {index}")
        return Case(block, pos, index, source["uid"], upstream_index, source["dataset"], source["prompt"])

    blocks = splits["confirm100_blocks"]
    require([b["block_id"] for b in blocks] == list(range(5)), "Wrong frozen block ids")
    all_cases = [case(b["block_id"], pos, idx)
                 for b in blocks for pos, idx in enumerate(b["indices"])]
    require(len({c.index for c in all_cases}) == 100
            and {c.index for c in all_cases} == set(splits["confirm100_indices"]),
            "Invalid confirm100 identity set")
    cal = [case(-1, pos, idx) for pos, idx in enumerate(splits["cal50_indices"])]
    require(len({c.index for c in cal}) == 50
            and not {c.index for c in all_cases}.intersection(c.index for c in cal),
            "Calibration overlaps with confirmation")
    require(not set(splits["dev50_indices"]).intersection(c.index for c in (*cal, *all_cases)),
            "Development overlaps with calibration or confirmation")
    require(len({c.uid for c in (*cal, *all_cases)}) == 150, "Repeated source UID")
    require(len({c.upstream_index for c in (*cal, *all_cases)}) == 150, "Repeated upstream source index")
    for block in range(5):
        require([c.dataset for c in all_cases if c.block == block] == ["COCO"] * 10 + ["SDP"] * 10,
                "Wrong frozen position strata")
    a1 = [c for c in all_cases if c.pos % 10 < 5]
    b = [c for c in all_cases if c.pos % 10 < 4]
    a2 = [c for c in b if c.block < 4]
    for rows, per in ((a1, 25), (b, 20), (a2, 16), (cal, 25)):
        require(Counter(c.dataset for c in rows) == {"COCO": per, "SDP": per}, "Unbalanced cohort")
    return {"a1": a1, "a2": a2, "b": b, "cal": cal}


def seed_for(*parts):
    text = canonical(parts)
    return int.from_bytes(sha256(b"p0-fresh-generation-v1|" + text).digest()[:8], "big") & (2**63 - 1)


def generation_lock(manifest, queue, smoke):
    cal = queue["cal"]
    confirm = queue["a1"]
    aux = manifest["aux_pc_100"]
    require(len(aux) == PROTOCOL["pc_cal_n"] and [r["aux_idx"] for r in aux] == list(range(100)),
            "Wrong frozen randomized-PC source table")
    require(len({r["image_id"] for r in aux}) == len(aux), "Duplicated PC source identity")
    require(len({c.uid for c in (*cal, *confirm)}) == len(cal) + len(confirm), "Calibration/confirm source overlap")
    prefix = "smoke" if smoke else "full"
    normalize = lambda prompt: " ".join(prompt.casefold().split())
    prompt_set = {normalize(c.prompt) for c in (*cal, *confirm)}
    selected = aux[:PROTOCOL["smoke_pc_n"]] if smoke else aux
    identities = [{"aux_idx": r["aux_idx"], "image_id": str(r["image_id"]), "prompt": r["prompt"],
                   "generation_seed": seed_for(prefix, "aux-pc", r["image_id"])} for r in selected]
    generation = {name: [{"uid": c.uid, "generation_seed": seed_for(prefix, track, "signs", c.uid)}
                         for c in cases] for name, track, cases in (
                             ("A_cal", "A", cal), ("A_confirm", "A", confirm),
                             ("B_cal", "B", cal), ("B_confirm", "B", queue["b"]))}
    seeds = [r["generation_seed"] for rows in generation.values() for r in rows] + [
        r["generation_seed"] for r in identities]
    require(len(seeds) == len(set(seeds)), "Generation recipes must have disjoint seeds")
    lock = {"generation": generation, "aux_pc": [{k: v for k, v in r.items() if k != "prompt"} for r in identities],
            "aux_pc_prompt_overlap": sum(normalize(r["prompt"]) in prompt_set for r in identities)}
    return identities, lock


def smoke_queue(queue):
    return {**{name: smoke_cases(rows) for name, rows in queue.items() if name != "cal"},
            "cal": [c for dataset in ("COCO", "SDP") for c in [c for c in queue["cal"] if c.dataset == dataset][:PROTOCOL["smoke_cal50_n"] // 2]]}


def smoke_cases(rows):
    return [next(c for c in rows if c.dataset == dataset) for dataset in ("COCO", "SDP")]


def verdict(row, threshold, reference, *, lower=None, appd=False):
    require((threshold is None or math.isfinite(threshold)) and
            (lower is None or threshold is not None and math.isfinite(lower) and lower <= threshold),
            "Invalid operating point")
    if not row["sign"]:
        return "Unwatermarked"
    score = row["score"]
    if appd:
        if not row["ecc"]:
            return "Forged" if row["T_orig"] < 2. else "Unverified"
    elif row[reference]["z"] is None:
        return "Unverified"
    elif row[reference]["z"] < 5.:
        return "Forged"
    if not row["ecc"]:
        return "Unverified"
    if score is None:
        return "Forged"
    if threshold is None:
        return "Unverified"
    if score >= threshold:
        return "Watermarked"
    return "Unverified" if lower is not None and score >= lower else "Forged"


def with_pc(row, threshold, ref_field, appd=False):
    before = verdict(row, threshold, ref_field, appd=appd)
    return {**row, "before": before, "after": post_pc_verdict(before, row["pc_alert"])}


def outcome_counts(rows):
    summary = {"n": len(rows), "sign": sum(r["sign"] for r in rows), "ecc": sum(r["ecc"] for r in rows)}
    for endpoint in ("before", "after"):
        counts = Counter(r[endpoint] for r in rows)
        require(set(counts) <= set(VERDICTS), "Unknown four-way verdict")
        summary[endpoint] = {v: counts[v] for v in VERDICTS}
        summary[f"{endpoint}_accept_rate"] = counts["Watermarked"] / len(rows) if rows else None
        summary[f"{endpoint}_forged_rate"] = counts["Forged"] / len(rows) if rows else None
    summary["pc_evaluated"] = sum(r["pc_alert"] is not None for r in rows)
    summary["pc_alerts"] = sum(r["pc_alert"] is True for r in rows)
    return summary


def pareto(rows):
    """Nondomination on realized accept, LPIPS and capped PSNR, within a cover/method cell."""
    def dominates(left, right):
        a = (int(left["after"] == "Watermarked"), -left["lpips"], left["psnr"])
        b = (int(right["after"] == "Watermarked"), -right["lpips"], right["psnr"])
        return all(x >= y for x, y in zip(a, b)) and a != b

    return [row for row in rows if not any(dominates(other, row) for other in rows)]
