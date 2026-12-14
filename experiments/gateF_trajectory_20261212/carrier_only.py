"""Post hoc test of a carrier-only veto fitted on DCT and applied to both arms."""
from pathlib import Path
import json
import numpy as np

import audit_veto as a
import evaluate as e
import probe as p
import supplement as s

MODES = ("terminal", "spectrum", "R", "R_and_endpoint", "two_state", "trajectory",
         "trajectory_unkeyed", "trajectory_all")


def features(z, mode):
    z = np.asarray(z)
    c = z[:, 5]
    r = z[:, 11]
    if mode == "terminal":
        return np.array([c.mean()])
    if mode == "spectrum":
        return c
    if mode == "R":
        return np.array([r[1:6].mean()])
    if mode == "R_and_endpoint":
        return np.array([r[1:6].mean() + c[1:6].mean()])
    if mode == "two_state":
        return np.r_[c, r]
    if mode == "trajectory":
        return z[:, [5, *range(11, 16)]].ravel()
    if mode == "trajectory_unkeyed":
        return z[:, [*range(6,11), *range(16,22)]].ravel()
    if mode == "trajectory_all":
        return z.ravel()
    raise ValueError(mode)


def fit(data, mode):
    if mode in ("terminal", "R", "R_and_endpoint"):
        return np.ones(1)
    def collect(conditions):
        return np.stack([features(r["profile"], mode) for c in conditions for b in range(5)
                         for r in data["C",b,c] if r["eligible"]])
    pos, neg = collect(("clean", *p.EDITS)), collect((p.IMPRINT[0],))
    cov = (np.cov(pos.T) + np.cov(neg.T)) / 2
    scale = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    reg = cov / np.outer(scale, scale) + .1 * np.eye(len(scale))
    return np.linalg.solve(reg, (pos.mean(0)-neg.mean(0))/scale) / scale


def score(rows, mode, w):
    return np.array([features(r["profile"], mode) @ w if r["eligible"] else -np.inf for r in rows])


def apply(data, arm, parameters, ledger):
    cal = data["cal",0,"clean"]
    cuts = {k: e.threshold(score(cal,k,w), sum(r["eligible"] for r in cal)) for k,w in parameters.items()}
    table = {}
    for c in p.CONDITIONS:
        if not all(("D", b, c) in data for b in range(8)):
            continue
        rows = [x for b in range(8) for x in data["D",b,c]]
        base = np.array([ledger[c,arm,"matched92",b,i]["post_pc_accept"] for b in range(8) for i in range(16)])
        entry = table[c] = {}
        for m,w in parameters.items():
            decision = score(rows, m, w) >= cuts[m]
            out = base & decision
            entry[m] = dict(post=int(out.sum()), mask=s.pack(out), veto_alone=int(decision.sum()),
                            by_block=out.reshape(8,16).sum(1).tolist())
    if set(p.EDITS) <= table.keys():
        table["dist9"] = e.totals(table, parameters)
    return dict(cuts=cuts, results=table)


def main(partial=False):
    dct = e.load(False)[0]
    appd = a.spatial(partial)[0]
    ledger = e.original()
    weights = {m: fit(dct, m) for m in MODES}
    return dict(partial=partial, analysis_sha=p.digest(Path(__file__)),
                coefficients={k:w.tolist() for k,w in weights.items()},
                dct=apply(dct,p.ARM,weights,ledger), appd=apply(appd,e.APPD,weights,ledger))


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
