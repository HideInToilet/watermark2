"""Supplementary readouts and paired binary masks for independent checks."""
from pathlib import Path
import json

import numpy as np

import analytic
import evaluate as e
import probe as p


def freeze(data):
    train = [x for c in ("clean", *p.EDITS) for i in range(5) for x in data["C", i, c]]
    neg = [x for i in range(5) for x in data["C", i, p.IMPRINT[0]]]
    cal = data["cal", 0, "clean"]
    e.require((len(train), len(neg), len(cal)) == (400, 40, 50), "Bad C sample")
    weights = {m: e.fit(train, neg, m).tolist() for m in e.MODELS}
    vals = [predict(r, weights) for r in cal]
    cuts = {k: {str(n): e.threshold([x.get(k, -np.inf) for x in vals], n) for n in (47, 49, 50)}
            for k in vals[0]}
    return dict(weights=weights, cuts=cuts)


def predict(row, weights):
    if not row["eligible"]:
        return {}
    result = {k: float(e.vector(row, k) @ np.asarray(w)) for k, w in weights.items()}
    result.update(analytic.readout(row))
    e.require(np.isfinite(list(result.values())).all(), "Invalid score")
    return result


def decisions(row, frozen):
    scores = predict(row, frozen["weights"])
    return {k: [scores.get(k, -np.inf) >= cut[str(n)] for n in (47, 49, 50)]
            for k, cut in frozen["cuts"].items()}


def pack(values):
    return np.packbits(values, bitorder="big").tobytes().hex()


def report(frozen, data, primary):
    ledger = e.original()
    out = {}
    for c in p.CONDITIONS:
        rows = [r for i in range(8) for r in data["D", i, c]]
        pred = [decisions(r, frozen) for r in rows]
        get = lambda arm: [ledger[c, arm, "matched92", i, j] for i in range(8) for j in range(16)]
        pc = np.array([r["pc_flag"] for r in get(p.ARM)])
        ref = primary["results"][c]
        entry = {"pc": pack(pc), "eligible": pack([r["eligible"] for r in rows])}
        for label, arm in (("appd", e.APPD), ("dct", p.ARM)):
            entry[label] = pack([r["post_pc_accept"] for r in get(arm)])
        for k in frozen["cuts"]:
            m = np.array([x[k] for x in pred]).T
            if k in e.MODELS:
                for name, value in e.counts(m[0], pc).items():
                    e.require(ref[k][name] == value, "Readout mismatch")
            entry[k] = [pack(x) for x in m]
        out[c] = entry
    return out


if __name__ == "__main__":
    data, _ = e.load(False)
    frozen = freeze(data)
    e.require(frozen == p.read(Path("frozen.json")), "Calibration drift")
    primary = p.read(Path("results.json"))
    print(json.dumps(dict(pre_masks=report(frozen, data, primary), script_sha=p.digest(Path(__file__)),
                          analytic_sha=p.digest(Path(analytic.__file__)), frozen_sha=p.digest(Path("frozen.json"))),
                     indent=2, allow_nan=False))
