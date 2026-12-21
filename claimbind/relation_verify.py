"""Blind component checks for the enumerative statement format."""
from __future__ import annotations

import math

from claimbind.relation32 import INVERSE, unpack, rank
from claimbind.verifier_v5 import VerifierThresholdsV5, verify_single_claim_v5


def directions(a, b, threshold=0.1):
    """GenEval geometry on two xyxy boxes, with the first object as subject."""
    if len(a) != 4 or len(b) != 4 or not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError("Expected finite xyxy boxes")
    if any(q[j+2] <= q[j] for q in (a, b) for j in (0, 1)):
        raise ValueError("Expected positive dimensions")
    offsets = [(a[j]+a[j+2]-b[j]-b[j+2])/2 for j in (0, 1)]
    scale = math.hypot(*offsets)
    out = set()
    for j, (negative, positive) in enumerate((("left of", "right of"), ("above", "below"))):
        width = (a[j+2]-a[j]) + (b[j+2]-b[j])
        if abs(offsets[j])-threshold*width > 0.5*scale:
            out.add(negative if offsets[j] < 0 else positive)
    return out


def object_check(engine, image, c):
    a = verify_single_claim_v5(engine, image, c, th=VerifierThresholdsV5())
    result = {"status": a["status"]}
    if c.kind == "count":
        # The old one-object tolerance changes the meaning of an exact count.
        d, v = a["n_det"], a["vlm_cnt"]
        result.update(det_count=d, vlm_count=v, tolerant=a["status"])
        if d == c.value and v == c.value:
            result["status"] = "CONFIRMED"
        elif d == v:
            result["status"] = "CONTRADICTED"
        else:
            result["status"] = "INCONCLUSIVE"
    if "matched_box" in a:
        result["box"] = a["matched_box"]["box"]
        result["confidence"] = float(a["matched_box"]["score"])
    if "color_score" in a:
        result["color"] = a["color_score"]
    return result


def inspect(engine, image, statement):
    items = [object_check(engine, image, c) for c in statement.claims]
    local = all(x["status"] == "CONFIRMED" for x in items)
    rel = "NA"
    if statement.relation != "none":
        rel = "INCONCLUSIVE"
        if all("box" in x for x in items):
            axes = directions(items[0]["box"], items[1]["box"])
            if statement.relation in axes:
                rel = "CONFIRMED"
            elif INVERSE[statement.relation] in axes:
                rel = "CONTRADICTED"
    return {"checks": items, "objects": local, "relation": rel, "consistent": local and rel in ("NA", "CONFIRMED")}


def blind(engine, image, carrier, latent, vector, minimum):
    """Inputs are the query, public configuration and claimed issuer only."""
    d = carrier.decode_and_score_blind(latent, query_global_unit_vec=vector)
    rho = float(d["rho_global"])
    result = {
        "detected": bool(d["detected"]), "crc": bool(d["crc_ok"]),
        "global_pass": bool(d["detected"] and math.isfinite(rho) and rho >= minimum),
        "rho": rho if math.isfinite(rho) else None, "z": float(d["z_det"]),
        "payload": None, "objects": False, "consistent": False, "relation": "UNREAD",
        "checks": [], "full": False,
    }
    if not (result["detected"] and result["crc"]):
        return result
    try:
        s = unpack(d["l32_bits"])
    except ValueError:
        return result
    result["payload"] = rank(s)
    result.update(inspect(engine, image, s))
    result["full"] = bool(result["global_pass"] and result["consistent"])
    return result
