"""Track B matched carrier tests, shell sweep and geometry/regen robustness."""

from itertools import product

import numpy as np
from PIL import ImageFilter

from experiments.gateC_confirm_20261203 import gateC_core as core

from . import assets, carrier
from .calibration import eligible_score, fit_points, require_operating_points
from .protocol import (APPD, ATTENUATION, B1_ARMS, B2_GRID, CONTRASTS, DCT, DIST9, FULL,
                       GEOMETRY, PROTOCOL, REGEN, SHELL_DINO, SHELL_SSCD, SPATIAL,
                       outcome_counts, require, seed_for, with_pc)
from .runtime import geometry, pixel_sha

B1_CONDITIONS = ("clean", *DIST9, "reprompt_sd21", "sibling_imprint_150", "cross_imprint_150")
B2_CONDITIONS = ("clean", *DIST9)
B3_CONDITIONS = ("clean", *GEOMETRY, *REGEN, *(f"shell_{x}" for x in ATTENUATION),
                 *(f"blur_{x}" for x in ATTENUATION))
IMPRINTS = ("sibling_imprint_150", "cross_imprint_150")
FIDELITY = ("lpips", "sscd", "psnr", "cos_z", "energy_l2_sq", "ll_leak_l2_sq", "ll_leak_frac")


def jobs(cohorts, smoke):
    cal = [f"b.cal.{c.id}" for c in cohorts["cal"]]
    confirm = [f"b1.{c.id}" for c in cohorts["b"]] + [f"b3.{c.id}" for c in cohorts["b"]]
    return cal + confirm + ([] if smoke else [f"b2.{c.id}" for c in cohorts["b"]])


def make_drafts(panel, case, key, signs):
    return {is_dct: panel.draft(case, key, signs, dct=is_dct)
            for is_dct in (False, True)}


def releases_b1(panel, case, key, signs, *, drafts=None):
    drafts = make_drafts(panel, case, key, signs) if drafts is None else drafts
    anchor = core.binarize_sscd(panel.ms.sscd(drafts[True])[None], panel.q)[0]
    results = {}
    for arm in B1_ARMS:
        ch = carrier.channel(arm)
        draft = drafts[ch.is_dct]
        image, embed, _ = panel.release(case, arm, key, signs, ch, draft,
                                         payload=anchor if arm in (SPATIAL, FULL) else None)
        results[arm] = image, ch, {**embed, **panel.ms.fidelity(draft, image)}
    carrier.matched_energy(results[SPATIAL][2] | {"fallback": False}, results[FULL][2] | {"fallback": False})
    return results, drafts[True]


def releases_b3(panel, case, key, signs, drafts):
    result = {}
    for arm in (DCT, APPD):
        ch = carrier.channel(arm)
        draft = drafts[ch.is_dct]
        f = panel.ms.feature(draft, arm)
        payload = f if arm == APPD else core.binarize_sscd(f[None], panel.q)[0]
        embedded = ch.embed(case.pos, key.k_prng, *signs, payload)
        require(not embedded["fallback"], "B3 release failed to encode its payload")
        z = embedded["z_wm"]
        result[arm] = panel.ms.generate(case.prompt, z), ch, z
    return result


def loss_points(ms, case, image, z, *, smoke):
    blur = {name: ms.fidelity(image, image.filter(ImageFilter.GaussianBlur(radius)))
            for name, radius in zip(ATTENUATION, PROTOCOL["b3_blur_radii"])}
    grid = PROTOCOL["b3_attenuation_grid"]
    if smoke:
        grid = (0., .5, 1.)
    points = {str(factor): ms.fidelity(image, ms.generate(case.prompt, carrier.attenuate(z, factor)))
              for factor in grid}
    return {"blur": blur, "attenuation": points}


def grid_releases(panel, case, key, signs, draft, *, skip=()):
    payload = core.binarize_sscd(panel.ms.sscd(draft)[None], panel.q)[0]
    for radius, slots in B2_GRID:
        if (radius, slots) in skip:
            continue
        ch = carrier.channel(SHELL_SSCD, r_min=radius, slots=slots)
        embedded = ch.embed(case.pos, key.k_prng, *signs, payload)
        image = panel.ms.generate(case.prompt, embedded["z_wm"])
        yield f"r{radius}_m{slots}", ch, embedded, image


def calibration_case(panel, case, *, smoke):
    key, signs = panel.key(case), panel.signs(case)
    drafts = make_drafts(panel, case, key, signs)
    releases, _ = releases_b1(panel, case, key, signs, drafts=drafts)
    scores, all_coordinate_scores = {}, {}
    for arm, (image, ch, _) in releases.items():
        row = panel.observation(image, key, ch, arm)
        scores[arm] = eligible_score(row, arm, "Z1_shell" if ch.is_dct else "Z1_all")
        all_coordinate_scores[arm] = eligible_score(row, arm, "Z1_all")
    grid_scores = {}
    if not smoke:
        grid_scores = {"r0_m2048": scores[FULL], "r24_m2048": scores[SHELL_SSCD]}
        for cell, ch, _, image in grid_releases(panel, case, key, signs, drafts[True], skip=((0, 2048), (24, 2048))):
            row = panel.observation(image, key, ch, SHELL_SSCD)
            grid_scores[cell] = eligible_score(row, SHELL_SSCD, "Z1_shell")
    b3 = releases_b3(panel, case, key, signs, drafts)
    b3_scores = {}
    for arm, (image, ch, _) in b3.items():
        row = panel.observation(image, key, ch, arm)
        b3_scores[arm] = eligible_score(row, arm, "Z1_shell" if ch.is_dct else "Z1_all")
    fit = {arm: loss_points(panel.ms, case, im, z, smoke=smoke) for arm, (im, _, z) in b3.items()}
    return {"uid": case.uid, "dataset": case.dataset, "clean_scores": scores,
            "clean_scores_all": all_coordinate_scores, "grid_scores": grid_scores, "b3_scores": b3_scores,
            "attenuation_fit": fit}

def mean(values):
    return float(np.mean(values))


def build_calibration(rows):
    results = fit_points(rows, "clean_scores")
    common_all = fit_points(rows, "clean_scores_all")
    fitted = {}
    for arm in (DCT, APPD):
        measurements = [x["attenuation_fit"][arm] for x in rows]
        targets = {level: {metric: mean([x["blur"][level][metric] for x in measurements])
                           for metric in ("psnr", "lpips")} for level in ATTENUATION}
        factors = list(measurements[0]["attenuation"])
        values = {factor: {metric: mean([x["attenuation"][factor][metric] for x in measurements])
                           for metric in ("psnr", "lpips")} for factor in factors}

        def distance(factor, level):
            residuals = [(values[factor][m] - targets[level][m]) / unit
                         for m, unit in (("psnr", 3.), ("lpips", .05))]
            return sum(value * value for value in residuals)

        mild, moderate = min(((a, b) for a, b in product(factors, repeat=2) if float(a) >= float(b)),
                             key=lambda x: (distance(x[0], "mild") + distance(x[1], "moderate"), x))
        fitted[arm] = {level: {"factor": float(factor), "blur": targets[level], "shell": values[factor],
                               "scaled_squared_error": distance(factor, level)}
                       for level, factor in zip(ATTENUATION, (mild, moderate))}
    return {"n": len(rows), "cohort_uids": [r["uid"] for r in rows], "arm_points": results,
            "arm_points_all": common_all, "grid_points": fit_points(rows, "grid_scores"),
            "b3_points": fit_points(rows, "b3_scores"), "attenuation": fitted}


def b1(panel, case, calibration, *, smoke):
    key, signs = panel.key(case), panel.signs(case)
    releases, bare_draft = releases_b1(panel, case, key, signs)
    same_z_t = carrier.draft_latent(key, case.pos, signs[0], dct=True)
    bare_release = panel.ms.generate(case.prompt, same_z_t)
    bare = {**panel.ms.fidelity(bare_draft, bare_release), "pass1_pixel_sha256": pixel_sha(bare_draft),
            "pass2_pixel_sha256": pixel_sha(bare_release), "energy_l2_sq": 0.,
            "paired_z_t_sha256": carrier.array_sha(same_z_t),
            "sscd_to_paired_shell_release": releases[SHELL_SSCD][2]["sscd"],
            "lpips_to_paired_shell_release": releases[SHELL_SSCD][2]["lpips"]}
    observations = {}
    sibling = panel.sibling(case)
    cover = panel.cover(case)
    conditions = B1_CONDITIONS
    steps = PROTOCOL["smoke_imprint_updates" if smoke else "imprint_updates"]
    matched_seeds = panel.ledger.seeds(f"b1.{case.id}.matched", len(conditions))
    for arm, (release, ch, fidelity) in releases.items():
        measures = {}
        score_point = calibration["arm_points"][arm]["chosen_threshold"]
        clean = panel.ms.invert(release)
        for condition, seed in zip(conditions, matched_seeds):
            z = None
            objective = None
            if condition == "reprompt_sd21":
                query = panel.reprompt(case, clean)
            elif condition in IMPRINTS:
                background = sibling if condition == IMPRINTS[0] else cover
                query, objective = panel.ms.imprint(background, clean, steps)
            else:
                query = panel.ms.distortion(release, condition, seed_for("b1", case.uid, condition) % 2**32)
                z = clean if condition == "clean" else None
            row = panel.score(query, key, ch, arm, score_point, latent=z,
                              pc_seed=None if condition in IMPRINTS or condition == "reprompt_sd21" else seed)
            common = with_pc(row, calibration["arm_points_all"][arm]["chosen_threshold"], "Z1_all")
            row.update(before_all=common["before"], after_all=common["after"])
            if objective:
                row.update(objective, cover_fidelity=panel.ms.fidelity(background, query))
            measures[condition] = row
        observations[arm] = {"pass1_pass2": fidelity, "conditions": measures}
    return {"uid": case.uid, "dataset": case.dataset, "arms": observations, "bare_dct_gspp": bare}


def b2(panel, case, calibration):
    key, signs = panel.key(case), panel.signs(case)
    draft = panel.draft(case, key, signs, dct=True)
    results = {}
    for cell, ch, embedded, image in grid_releases(panel, case, key, signs, draft):
        embedding = {k: embedded[k] for k in (
            "cos_z", "energy_l2_sq", "ll_leak_l2_sq", "ll_leak_frac", "slot_sig", "fallback")}
        statistic = {}
        for condition in B2_CONDITIONS:
            query = panel.ms.distortion(image, condition, seed_for("b2", case.uid, condition) % 2**32)
            point = calibration["grid_points"][cell]["chosen_threshold"]
            statistic[condition] = panel.score(query, key, ch, SHELL_SSCD, point)
        results[cell] = {"pass1_pass2": {**embedding, **panel.ms.fidelity(draft, image)}, "conditions": statistic}
    return {"uid": case.uid, "dataset": case.dataset, "cells": results}


def b3(panel, case, calibration):
    key, signs = panel.key(case), panel.signs(case)
    drafts = make_drafts(panel, case, key, signs)
    outputs = {}
    pc_seeds = panel.ledger.seeds(f"b3.{case.id}.matched", len(B3_CONDITIONS))
    for arm, (release, ch, z) in releases_b3(panel, case, key, signs, drafts).items():
        outcomes = {}
        point = calibration["b3_points"][arm]["chosen_threshold"]
        for condition, pc_seed in zip(B3_CONDITIONS, pc_seeds):
            setting = {}
            if condition == "clean":
                query = release
            elif condition in GEOMETRY:
                query = geometry(release, condition)
            elif condition in REGEN:
                strength = int(condition[-2:]) / 100.
                query = panel.ms.regen_sd15(release, strength, seed_for("b3_regen", case.uid, condition))
                setting = {"checkpoint_revision": assets.SD15_REV, "strength": strength}
            elif condition.startswith("shell_"):
                level = condition.removeprefix("shell_")
                factor = calibration["attenuation"][arm][level]["factor"]
                query = panel.ms.generate(case.prompt, carrier.attenuate(z, factor))
                setting = {"attenuation_factor": factor, "radius_min": 24}
            else:
                level = condition.removeprefix("blur_")
                radius = dict(zip(ATTENUATION, PROTOCOL["b3_blur_radii"]))[level]
                query = release.filter(ImageFilter.GaussianBlur(radius))
                setting = {"gaussian_blur_radius": radius}
            row = panel.score(query, key, ch, arm, point, pc_seed=pc_seed)
            outcomes[condition] = {**row, **setting, **panel.ms.fidelity(release, query),
                                   "S_asym": row["score"] if arm == DCT else None,
                                   "weighted_llr": row["score"] if arm == APPD else None}
        outputs[arm] = outcomes
    return {"uid": case.uid, "dataset": case.dataset, "arms": outputs}


def summarized_reference(rows):
    result = outcome_counts(rows)
    for field in ("Z1_all", "Z1_shell"):
        values = [r[field]["z"] for r in rows if r[field]["z"] is not None]
        result[field] = {"n": len(values), "mean": mean(values) if values else None}
    return result


def summarize_b1(rows):
    result = {}
    common = tuple(rows[0]["arms"][SPATIAL]["conditions"])
    for arm in B1_ARMS:
        arms = [r["arms"][arm] for r in rows]
        result[arm] = {
            "n": len(arms), "pass1_pass2": {m: mean([r["pass1_pass2"][m] for r in arms]) for m in FIDELITY},
            "conditions": {condition: summarized_reference([r["conditions"][condition] for r in arms])
                           for condition in common},
        }

    def contrasts(left, right, common_all):
        result = {}
        for condition, endpoint in product(common, ("before", "after")):
            name = endpoint + "_all" if common_all else endpoint
            difference = [(r["arms"][left]["conditions"][condition][name] == "Watermarked")
                          - (r["arms"][right]["conditions"][condition][name] == "Watermarked") for r in rows]
            result[f"{condition}_{endpoint}"] = {"n_pairs": len(rows), "delta_acceptance": mean(difference),
                                                  "left_only": difference.count(1), "right_only": difference.count(-1)}
        return result

    return {"arms": result, "matched_acceptance_contrasts": {
                key: contrasts(*pair, common_all=pair[0] != SHELL_DINO) for key, pair in CONTRASTS.items()},
            "matched_pass1_pass2_contrasts": {key: {m: mean([
                r["arms"][pair[0]]["pass1_pass2"][m] - r["arms"][pair[1]]["pass1_pass2"][m] for r in rows
            ]) for m in FIDELITY} for key, pair in CONTRASTS.items()},
            "channel_feature_interaction_identified": False, "missing_crossed_cell": PROTOCOL["missing_crossed_cell"],
            "bare_dct_gspp": {"n": len(rows), **{m: mean([r["bare_dct_gspp"][m] for r in rows])
                                               for m in ("lpips", "sscd", "lpips_to_paired_shell_release",
                                                         "sscd_to_paired_shell_release")}}}


def summarize_b2(rows):
    return {cell: {"n": len(rows), "fallbacks": sum(r["cells"][cell]["pass1_pass2"]["fallback"] for r in rows),
                   "pass1_pass2": {m: mean([r["cells"][cell]["pass1_pass2"][m] for r in rows]) for m in FIDELITY},
                   "conditions": {name: outcome_counts([r["cells"][cell]["conditions"][name] for r in rows])
                                  for name in B2_CONDITIONS}}
            for cell in rows[0]["cells"]} if rows else {}


def b2_progression(rows):
    radii = sorted({r for r, _ in B2_GRID})
    slots = sorted({m for _, m in B2_GRID})
    pairs = [(f"r{r}_m{m}", f"r{r_next}_m{m}", "radius") for r, r_next in zip(radii, radii[1:]) for m in slots]
    pairs += [(f"r{r}_m{m}", f"r{r}_m{m_next}", "slots") for m, m_next in zip(slots, slots[1:]) for r in radii]
    result = []
    for base, comparison, coordinate in pairs:
        blocks = [(row["cells"][base], row["cells"][comparison]) for row in rows]
        metrics = {metric: mean([b["pass1_pass2"][metric] - a["pass1_pass2"][metric] for a, b in blocks])
                   for metric in FIDELITY}
        conditions = {}
        for condition in B2_CONDITIONS:
            paired = [(a["conditions"][condition], b["conditions"][condition]) for a, b in blocks]
            conditions[condition] = {
                "delta_ecc": mean([int(b["ecc"]) - int(a["ecc"]) for a, b in paired]),
                "delta_acceptance": mean([int(b["before"] == "Watermarked") - int(a["before"] == "Watermarked")
                                          for a, b in paired]),
            }
        result.append({"n_pairs": len(blocks), "base": base, "comparison": comparison,
                       "coordinate": coordinate, "delta_pass1_pass2": metrics, "conditions": conditions})
    return result



def summarize_b3(rows):
    summary = {}
    for arm in (DCT, APPD):
        by_condition = {}
        for condition in B3_CONDITIONS:
            data = [r["arms"][arm][condition] for r in rows]
            counts = outcome_counts(data)
            layer = {"Z1_shell": [r["Z1_shell"]["z"] for r in data], "S_asym": [r["S_asym"] for r in data],
                     "weighted_llr": [r["weighted_llr"] for r in data],
                     "pc_ham_drift": [r["pc_drift"]["ham_bits"] for r in data],
                     "pc_cos_drift": [r["pc_drift"].get("cos_drift") for r in data]}
            metrics = {}
            for m, vals in layer.items():
                vals = [v for v in vals if v is not None]
                metrics[m] = {"n": len(vals), "mean": mean(vals) if vals else None}
            by_condition[condition] = {**counts, "layers": metrics, "false_forgery_rate": counts["after_forged_rate"],
                                       **{m: mean([r[m] for r in data]) for m in ("lpips", "psnr", "sscd")}}
        summary[arm] = by_condition
    return summary


def run(panel, cohorts, *, smoke):
    ledger = panel.ledger
    observations = [ledger.run(f"b.cal.{c.id}", lambda: calibration_case(panel, c, smoke=smoke)) for c in cohorts["cal"]]
    calibration = ledger.freeze("semantic_calibration", build_calibration(observations))
    for name in ("arm_points", "arm_points_all", "b3_points"):
        require_operating_points(calibration[name])
    panel.ensure_pc()
    rows_1 = [ledger.run(f"b1.{c.id}", lambda: b1(panel, c, calibration, smoke=smoke)) for c in cohorts["b"]]
    rows_2 = ([] if smoke else
              [ledger.run(f"b2.{c.id}", lambda: b2(panel, c, calibration)) for c in cohorts["b"]])
    rows_3 = [ledger.run(f"b3.{c.id}", lambda: b3(panel, c, calibration)) for c in cohorts["b"]]
    return {"calibration": calibration, "b1": summarize_b1(rows_1), "b2": summarize_b2(rows_2),
            "b2_paired_progression": b2_progression(rows_2) if rows_2 else [],
            "b3": summarize_b3(rows_3)}
