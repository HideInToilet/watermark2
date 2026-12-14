"""Exploratory two-state controls selected on the Gate C archives."""
import numpy as np


def readout(row):
    x = np.array(row["profile"])
    # Mean residual cosine for the five intermediate bands, VAE input vs DDIM endpoint.
    r = float(x[1:6, 11].mean())
    s = row["semantic"]
    return {"residual": r, "residual_plus_semantic": r + 0.5 * s,
            "bounded_residual": min(r, 0.0) + 0.5 * s,
            "semantic_floor": min(r + 0.5 * s, s - 0.10)}
