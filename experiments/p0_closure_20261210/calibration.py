"""Fresh clean-score operating points and shared randomized-PC calibration."""

import numpy as np

from experiments.gateC_confirm_20261203 import gateC_core as core
from experiments.gateC_confirm_20261203.stageC2_pgd_pc import pc_drift_dinov2, pc_drift_sscd

from .ledger import Ledger, exclusive
from .protocol import APPD, PROTOCOL, require


def eligible_score(row, arm, reference):
    if not row["sign"] or not row["ecc"] or row["score"] is None:
        return None
    if arm == APPD:
        return row["score"]
    z = row[reference]["z"]
    return row["score"] if z is not None and z >= PROTOCOL["a1_veto"] else None


def fit_point(values):
    require(values and all(v is None or np.isfinite(v) for v in values), "Invalid clean calibration row")
    eligible = [v for v in values if v is not None]
    result = core.calibrate_unconditional_threshold(
        [v if v is not None else float("-inf") for v in values], PROTOCOL["cal_target_tpr"])
    if result["feasible"]:
        chosen, name = result["threshold"], "matched_clean_t94"
    elif eligible:
        chosen, name = min(eligible), "maximum_eligible_recall"
    else:
        chosen, name = None, "no_eligible_clean_scores"
    return {**result, "chosen_threshold": chosen, "point": name}


def fit_points(rows, field):
    names = tuple(rows[0][field])
    require(all(set(row[field]) == set(names) for row in rows), "Incomplete calibration arm roster")
    return {name: fit_point([row[field][name] for row in rows]) for name in names}


def require_operating_points(points):
    unavailable = [name for name, point in points.items() if point["chosen_threshold"] is None]
    require(not unavailable, f"No eligible clean calibration scores for {unavailable}")


def pc_observation(ms, entry, noise_seed, q_public, q_secret):
    latent = np.random.default_rng(entry["generation_seed"]).standard_normal((4, 64, 64)).astype(np.float32)
    raw = ms.generate(entry["prompt"], latent)
    purified = ms.purify(raw, noise_seed)
    a, b = ms.sscd(raw), ms.sscd(purified)
    public = pc_drift_sscd(a, b, q_public)
    private = pc_drift_sscd(a, b, q_secret)
    dino = pc_drift_dinov2(ms.feature(raw, APPD), ms.feature(purified, APPD))
    return {"aux_idx": entry["aux_idx"], "image_id": entry["image_id"],
            "generation_seed": entry["generation_seed"], "purifier_seed": noise_seed,
            "sscd_q128_ham": public["ham_bits"], "secret_q128_ham": private["ham_bits"],
            "sscd_cos_drift": public["cos_drift"], "dinov2_128_ham": dino["ham_bits"]}


def pc_thresholds(rows):
    require(rows and len({r["generation_seed"] for r in rows}) == len(rows)
            and len({r["purifier_seed"] for r in rows}) == len(rows)
            and len({r["image_id"] for r in rows}) == len(rows), "Duplicated PC calibration identity")
    cutoffs = {}
    for field in ("sscd_cos_drift", "sscd_q128_ham", "secret_q128_ham", "dinov2_128_ham"):
        values = [row[field] for row in rows]
        require(np.isfinite(values).all(), f"Nonfinite raw PC calibration drift {field}")
        cutoffs[field + "_q99"] = float(np.quantile(values, .99, method="higher"))
    return cutoffs


def shared_pc(root, ms, entries, config, q_public, q_secret):
    jobs = [f"pc.aux.{r['aux_idx']:03d}" for r in entries]
    with exclusive(root, blocking=True):
        ledger = Ledger(root, config, jobs, max_blobs=0)
        try:
            rows = [ledger.run(name, lambda: pc_observation(
                ms, entry, ledger.seeds(name, 1)[0], q_public, q_secret))
                for name, entry in zip(jobs, entries)]
            value = {**pc_thresholds(rows), "n": len(rows), "quantile": .99, "quantile_method": "higher",
                     "source_table": "aux_pc_100", "purifier": ms.purifier_metadata}
            frozen = ledger.freeze("cutoffs", value)
            ledger.complete({"cutoffs": frozen})
            return frozen
        except BaseException as error:
            ledger.fail(error)
            raise
