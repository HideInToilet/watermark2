"""Exploratory distance to genuine examples. Fit without negative labels."""
import numpy as np
import evaluate as e
import probe as p

VIEWS = ("semantic", "endpoint", "unkeyed", "partial", "full", "path_only")


def build(data, mode):
    groups = [np.stack([e.vector(r, mode) for b in range(5) for r in data["C", b, c]
                        if r["eligible"]]) for c in ("clean", *p.EDITS)]
    centers = np.stack([g.mean(0) for g in groups])
    residual = np.vstack([g - m for g, m in zip(groups, centers)])
    cov = residual.T @ residual / len(residual)
    scale = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    cov = cov / np.outer(scale, scale)
    precision = np.linalg.inv(cov + 0.1 * np.eye(len(scale)))

    def score(r):
        if not r["eligible"]:
            return -np.inf
        delta = (e.vector(r, mode) - centers) / scale
        if mode != "path_only":
            delta[:, 0] = np.minimum(delta[:, 0], 0)
        return -float(np.min(np.sum((delta @ precision) * delta, axis=1)))
    return score


def evaluate(data):
    orig = e.original()
    output = {}
    for mode in VIEWS:
        score = build(data, mode)
        cut = e.threshold([score(x) for x in data["cal", 0, "clean"]])
        out = output[mode] = {"cutoff": cut}
        for c in p.CONDITIONS:
            if not all(("D", b, c) in data for b in range(8)):
                continue
            flags = np.array([orig[c, p.ARM, "matched92", b, i]["pc_flag"] for b in range(8) for i in range(16)])
            pred = np.array([score(x) for b in range(8) for x in data["D", b, c]])
            out[c] = e.counts(pred >= cut, flags)
    return output


if __name__ == "__main__":
    import json
    print(json.dumps(evaluate(e.load(False)[0]), indent=2, allow_nan=False))
