"""Track A evaluation on archived Gate C releases and saved inverted A1 latents."""

from itertools import product

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core

from . import assets, carrier, robustness
from .panel import seed_for
from .protocol import (APPD, BENIGN, BUDGETS, DCT, LAMBDAS, PROTOCOL, RELEASE_POLICIES, SCRUBS,
                       outcome_counts, pareto, require, verdict)
from .runtime import open_rgb

A3_CONDITIONS = ("clean", "jpeg25", "blur3")
ATTACKS = (("tier1_q128", 0.), ("tier1_sscd512", 0.),
           *(("tier2_eot", weight) for weight in LAMBDAS),
           *(("tier3_imprint", weight) for weight in LAMBDAS))
ATTACK_CELLS = tuple((arm, q_mode, budget, tier, weight)
                     for arm, q_mode, budget, (tier, weight) in product(
                         (DCT, APPD), RELEASE_POLICIES, BUDGETS, ATTACKS)
                     if arm == DCT or q_mode == "public_q128")
THRESHOLD_OFFSETS = (0., .025, .05, .10, .15, .25)


def attack_name(case, cell):
    arm, q_mode, budget, tier, weight = cell
    return f"a2.{case.id}.{arm}.{q_mode}.{budget}.{tier}.{weight}"


def attack_cells(smoke):
    if not smoke:
        return ATTACK_CELLS
    return tuple(c for c in ATTACK_CELLS if c[2] == PROTOCOL["smoke_budget_255"]
                 and c[4] in (0., PROTOCOL["smoke_lambda"]))


def jobs(cohorts, smoke):
    return ([f"a1.{case.id}" for case in cohorts["a1"]]
            + [f"a3.{case.id}" for case in cohorts["a1"]]
            + [attack_name(case, cell) for case, cell in product(cohorts["a2"], attack_cells(smoke))])


def threshold(cal, arm):
    point = cal["arms"][arm]["plain_ddim50"]["primary_94"]
    require(point["feasible"], f"Frozen Gate C t94 point is infeasible for {arm}")
    return float(point["threshold"])


def a1(panel, case, operating_point):
    ms, ledger = panel.ms, panel.ledger
    release = open_rgb(assets.release_path(case, DCT, panel.archive))
    key = panel.key(case, frozen=True)
    ch = carrier.channel(DCT)
    rows = {}
    for condition in BENIGN:
        query = ms.distortion(release, condition, seed_for("a1", case.uid, condition) % 2**32)
        latent = (ledger.latent(f"a1.{case.id}.{condition}", lambda: ms.invert(query))
                  if condition in A3_CONDITIONS else ms.invert(query))
        row = panel.observation(query, key, ch, DCT, latent=latent)
        rows[condition] = row

    inverted = ledger.latent(f"a1.{case.id}.clean")
    for condition in SCRUBS:
        latent, mask = carrier.scrub(inverted, seed_for("a1_scrub", case.uid), condition.endswith("r24"))
        query = panel.reprompt(case, latent)
        rows[condition] = panel.observation(query, key, ch, DCT, resampled=mask)
        rows[condition]["n_resampled_at_injection"] = int(mask.sum())
    for row in rows.values():
        row["verdict_Z1_all"] = verdict(row, operating_point, "Z1_all")
        row["verdict_Z1_shell"] = verdict(row, operating_point, "Z1_shell")
    return {"uid": case.uid, "dataset": case.dataset, "n": len(rows), "conditions": rows}


def a3(panel, case):
    key = panel.key(case, frozen=True)
    ch = carrier.channel(DCT)
    path = assets.frozen_arm(case, DCT, panel.archive) / "rel_features.npz"
    with np.load(path, allow_pickle=False) as features:
        expected = features["h_true"][case.pos]
    require(expected.shape == (128,) and np.isin(expected, [0, 1]).all(), "Invalid frozen payload")
    results = {condition: carrier.decoder_comparison(
        panel.ledger.latent(f"a1.{case.id}.{condition}"), key, ch, case.pos, expected)
        for condition in A3_CONDITIONS}
    return {"uid": case.uid, "dataset": case.dataset, "n": len(results), "conditions": results}


def private_release(panel, case, key, ch, q):
    prep_path = assets.frozen_block(case, panel.archive) / "block_prep.npz"
    with np.load(prep_path, allow_pickle=False) as prep:
        signs = prep["sw"][case.pos], prep["sn"][case.pos]
        draft_feature = prep["emb_ddct"][case.pos]
    bits = core.binarize_sscd(draft_feature[None], q)[0]
    baked = ch.embed(case.pos, key.k_prng, *signs, bits)
    require(not baked["fallback"], "Private projection release exhausted the frozen slots")
    return panel.ms.generate(case.prompt, baked["z_wm"])


def run_attack(panel, case, cell, threshold_value, secret_q, *, prepared, smoke):
    arm, q_mode, budget, tier, weight = cell
    name = attack_name(case, cell)
    ms = panel.ms
    q = secret_q if q_mode == "secret_q128" else panel.q
    base, cover, released, embedding, target_z = prepared
    updates = PROTOCOL["smoke_imprint_updates" if smoke else "imprint_updates"]
    n_eot = (PROTOCOL["pgd_steps"] * PROTOCOL["eot_draws"] if tier == "tier2_eot"
             else updates if tier == "tier3_imprint" else 0)
    *eot, pc_seed = panel.ledger.seeds(name, n_eot + 1)
    extra = {"tier": tier, "lambda": weight, "arm": arm, "projection_mode": q_mode,
             "uid": case.uid, "dataset": case.dataset, "operating_point": threshold_value,
             "pgd_steps": PROTOCOL["pgd_steps"] if tier != "tier3_imprint" else None,
             "n_optimization_purifications": n_eot,
             "projection_sha256": carrier.array_sha(q) if arm == DCT else None}
    with ms.measure() as timing:
        if tier == "tier1_q128":
            image = robustness.released_q_pgd(ms, base, released, panel.q, budget)
        elif tier == "tier1_sscd512":
            image = robustness.align_pgd(ms, base, released, budget)
        elif tier == "tier2_eot":
            image = robustness.align_pgd(ms, base, released, budget, eot=eot, weight=weight)
        elif tier == "tier3_imprint":
            image, objective = robustness.joint_imprint(
                ms, base, cover, released, target_z, budget, weight, eot, updates)
            extra.update(objective)
        else:
            raise ValueError(f"Unknown attack tier {tier}")
        scored = robustness.evaluate(panel, (case, arm, budget), base, cover, image, embedding,
                                     threshold_value, q=q, pc_seed=pc_seed, timing={}, extra=extra)
    return {**scored, **timing}


def four_counts(values):
    return {v: sum(x == v for x in values) for v in ("Watermarked", "Forged", "Unverified", "Unwatermarked")}


def a1_summary(rows, operating_point):
    result = {}
    for condition in (*BENIGN, *SCRUBS):
        data = [r["conditions"][condition] for r in rows]
        scores = [r["Z1_shell"]["z"] for r in data if r["Z1_shell"]["z"] is not None]
        result[condition] = {
            "n": len(data), "n_Z1_all": sum(r["Z1_all"]["z"] is not None for r in data), "n_Z1_shell": len(scores),
            "Z1_shell_quantiles": (dict(zip(("0", "0.05", "0.25", "0.5", "0.75", "0.95", "1"),
                                           np.quantile(scores, [0., .05, .25, .5, .75, .95, 1.]).tolist()))
                                   if scores else None),
            "Z1_all_verdicts": four_counts([r["verdict_Z1_all"] for r in data]),
            "Z1_shell_verdicts": four_counts([r["verdict_Z1_shell"] for r in data]),
            "shell_unavailable": sum(r["Z1_shell"]["z"] is None for r in data),
            "preserved_shell_available": sum(r.get("preserved_Z1_shell", {}).get("z") is not None for r in data),
        }
        if condition in BENIGN:
            result[condition]["false_forgery_rate_Z1_all"] = result[condition]["Z1_all_verdicts"]["Forged"] / len(data)
            result[condition]["false_forgery_rate_Z1_shell"] = result[condition]["Z1_shell_verdicts"]["Forged"] / len(data)
    comparisons = {}
    for field in ("Z1_all", "Z1_shell"):
        comparisons[field] = []
        for offset in THRESHOLD_OFFSETS:
            lower = operating_point - offset
            benign_data = [verdict(r["conditions"][c], operating_point, field, lower=lower)
                           for r, c in product(rows, BENIGN)]
            scrub_data = [verdict(r["conditions"][c], operating_point, field, lower=lower)
                          for r, c in product(rows, SCRUBS)]
            comparisons[field].append({
                "th_forged": lower, "th_wm": operating_point,
                "benign_n": len(benign_data), "scrub_n": len(scrub_data),
                "benign_false_forgery_rate": benign_data.count("Forged") / len(benign_data),
                "benign_rejection_rate": 1. - benign_data.count("Watermarked") / len(benign_data),
                "scrub_rejection_rate": 1. - scrub_data.count("Watermarked") / len(scrub_data),
                "scrub_confirmed_forgery_rate": scrub_data.count("Forged") / len(scrub_data),
                "benign_verdicts": four_counts(benign_data), "scrub_verdicts": four_counts(scrub_data),
            })
    return {"conditions": result, "two_thresholds": comparisons}


def a3_summary(rows):
    return {condition: {name: {"n": len(rows), **{
        metric: sum(r["conditions"][condition][name][metric] for r in rows)
        for metric in ("sign", "index_recovered", "ecc", "payload_recovered")}}
        for name in ("constant8", "radial20")} for condition in A3_CONDITIONS}


def a2_summary(rows, smoke):
    cells = []
    for arm, mode, budget, tier, weight in attack_cells(smoke):
        data = [r for r in rows if (r["arm"], r["projection_mode"], r["budget_255"],
                                    r["tier"], r["lambda"]) == (arm, mode, budget, tier, weight)]
        cells.append({"arm": arm, "projection": mode, "budget_255": budget, "tier": tier, "lambda": weight,
                      **outcome_counts(data), **{f"mean_{metric}": float(np.mean([r[metric] for r in data]))
                                                  for metric in ("seconds", "lpips", "psnr")},
                      "peak_allocated_mib": max(r["peak_allocated_mib"] for r in data),
                      "peak_reserved_mib": max(r["peak_reserved_mib"] for r in data)})
    tier3 = [r for r in rows if r["tier"] == "tier3_imprint"]
    front = []
    for uid, arm, mode in sorted({(r["uid"], r["arm"], r["projection_mode"]) for r in tier3}):
        data = [r for r in tier3 if (r["uid"], r["arm"], r["projection_mode"]) == (uid, arm, mode)]
        front.extend({k: r[k] for k in ("uid", "cover_uid", "arm", "projection_mode", "budget_255",
                                        "lambda", "before", "after", "lpips", "psnr")} for r in pareto(data))
    return {"cells": cells, "tier3_pareto": front}


def run(panel, cohorts, cal, *, smoke):
    ledger = panel.ledger
    operating_points = {arm: threshold(cal, arm) for arm in (DCT, APPD)}
    a1_rows = [ledger.run(f"a1.{c.id}", lambda: a1(panel, c, operating_points[DCT])) for c in cohorts["a1"]]
    a3_rows = [ledger.run(f"a3.{c.id}", lambda: a3(panel, c)) for c in cohorts["a1"]]
    q_secret = carrier.projection(panel.secret)
    a2_rows = []
    for case in cohorts["a2"]:
        cover = panel.cover(case)
        key = panel.key(case, frozen=True)
        for arm, mode in ((DCT, "public_q128"), (DCT, "secret_q128"), (APPD, "public_q128")):
            cells = [cell for cell in attack_cells(smoke) if cell[:2] == (arm, mode)]
            prepared = None
            for cell in cells:
                def evaluate():
                    nonlocal prepared
                    if prepared is None:
                        base = open_rgb(assets.imprint_path(case, arm, panel.archive))
                        released = (private_release(panel, case, key, carrier.channel(arm), q_secret)
                                    if mode == "secret_q128"
                                    else open_rgb(assets.release_path(case, arm, panel.archive)))
                        prepared = base, cover, released, panel.ms.sscd(released), panel.ms.invert(released)
                    return run_attack(panel, case, cell, operating_points[arm], q_secret, prepared=prepared, smoke=smoke)
                a2_rows.append(ledger.run(attack_name(case, cell), evaluate))
    return {"a1": a1_summary(a1_rows, operating_points[DCT]), "a2": a2_summary(a2_rows, smoke), "a3": a3_summary(a3_rows)}
