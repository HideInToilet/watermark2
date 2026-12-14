"""Nested verifier. These scores may only veto an existing positive decision."""
import numpy as np

import evaluate as e
import probe as p


def stats(profile):
    z = np.asarray(profile)
    e.require(z.shape == (7, 22) and np.isfinite(z).all(), "Invalid profile")
    return {"residual": float(z[1:6, 11].mean()),
            "spectral": float(z[0, 5] - z[3:6, 5].mean()),
            "joint": float(z[1:6, 11].mean() + z[0, 5] - z[3:6, 5].mean())}


def thresholds(rows):
    scores = [stats(x["profile"]) for x in rows if x["eligible"]]
    e.require(len(rows) == 50 and len(scores) >= 47, "Insufficient calibration")
    return {k: min(x[k] for x in scores) for k in scores[0]}


def paired(rows, ledger, cuts):
    reference = np.array([x["post_pc_accept"] for x in ledger])
    e.require(len(rows) == len(reference) == 128, "Invalid pairing")
    out = {"base": reference}
    for k, cut in cuts.items():
        values = np.array([stats(x["profile"])[k] if x["eligible"] else -np.inf for x in rows])
        out[k] = reference & (values >= cut)
    return out
