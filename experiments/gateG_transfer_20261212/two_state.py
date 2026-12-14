"""Add the frozen Gate G veto after the base verifier's semantic and PC checks."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

PLAN = "f35fbd87263abe3bd80c6d25c83c81d38ba7455d96e3381ededb07b98197efe7"
BANDS = (0,8,16,24,40,56,72,91)
RADIUS = np.tile(np.hypot(*np.indices((64,64))).ravel(),4)
GROUPS = [np.flatnonzero((RADIUS >= a) & (RADIUS < b)) for a,b in zip(BANDS,BANDS[1:])]


def load_rule():
    data = Path(__file__).with_name("plan.json").read_bytes()
    if sha256(data).hexdigest() != PLAN:
        raise ValueError("Gate G plan digest changed")
    cfg = json.loads(data)["rule"]["readouts"]["two_state"]
    return np.asarray(cfg["coefficients"]), cfg["source_min"]


WEIGHTS, CUTOFF = load_rule()


def measure(x, y, k):
    """Input, endpoint and reconstructed template in the same DCT coordinates."""
    vectors = np.asarray([x,y,k], dtype=np.float64)
    if vectors.shape != (3,16384) or not np.isfinite(vectors).all():
        raise ValueError("Expected three finite four-channel 64 x 64 DCT vectors")
    feat = np.empty(14)
    for j, idx in enumerate(GROUPS):
        v = vectors[:,idx]
        norms = np.linalg.norm(v,axis=1)
        if (norms <= 1e-12).any() or not np.isfinite(norms).all():
            raise ValueError("Degenerate band")
        u, end, template = v/norms[:,None]
        a,b,c = u@template, u@end, end@template
        feat[j] = c
        feat[7+j] = (a-b*c)/np.sqrt(max(1e-12,(1-b*b)*(1-c*c)))
    return feat.round(8)


def apply(base_accepted, initial, endpoint, decoded, key, channel, transform):
    """Return (accepted, score). Failed base decisions spend no extra codec work."""
    if not isinstance(base_accepted, (bool,np.bool_)):
        raise TypeError("Pass a boolean base decision")
    if not base_accepted:
        return False,None
    if (decoded["invalid_input"] or not decoded["sign_detected"] or
            not decoded["eligible_for_accept"] or not decoded["ecc_decoded"]):
        return False,None
    signs = decoded["sigma_hat"]
    ref = channel.embed(decoded["index_hat"],key.k_prng,signs,signs,decoded["h_dec"])["z_wm"]
    features = measure(transform(initial),transform(endpoint),transform(ref))
    score = float(features@WEIGHTS)
    return score>=CUTOFF,score
