"""Gate F exploratory readout. Uses only the blind probe features for scoring."""
import argparse
from collections import Counter
from itertools import combinations_with_replacement
import json
import math
from pathlib import Path

import numpy as np
import probe as p
from schedule import PIN, scheduled

MODELS = ("semantic", "endpoint", "unkeyed", "partial", "full", "path_only")
APPD = "tripwire_appD_dinov2_128"
MARKERS = ("c735ee225fc86893baec3218eeacf224284ee0f2f341d5316bd710616db18d2a",
           "094e99a19053e20951fd8f4cad4998e6677de896ca54516d5e3cc10b7135c0fe")
ROOT = p.BASE / "gateF_trajectory_20261212" / PIN[:16]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def vector(row, mode):
    require(mode in MODELS and row["eligible"], "Invalid score input")
    z = np.asarray(row["profile"])
    require(z.shape == (7, 22) and np.isfinite(z).all(), "Malformed path")
    cols = {"semantic": [], "endpoint": [5], "unkeyed": [*range(6, 11), *range(16, 22)],
            "partial": [5, *range(11, 16)], "full": list(range(22)), "path_only": list(range(22))}
    return np.r_[[] if mode == "path_only" else [row["semantic"]], z[:, cols[mode]].ravel()]


def fit(pos, neg, mode):
    if mode == "semantic":
        return np.ones(1)
    a, b = (np.stack([vector(x, mode) for x in group if x["eligible"]]) for group in (pos, neg))
    cov = (np.cov(a.T) + np.cov(b.T)) / 2
    scale = np.sqrt(np.maximum(1e-12, np.diag(cov)))
    reg = cov / np.outer(scale, scale) + 0.1 * np.eye(len(scale))
    return np.linalg.solve(reg, (a.mean(0) - b.mean(0)) / scale) / scale


def scores(rows, mode, w):
    return np.array([float(vector(r, mode) @ w) if r["eligible"] else -np.inf for r in rows])


def threshold(values, required=47):
    valid = sorted((x for x in values if np.isfinite(x)), reverse=True)
    require(len(valid) >= required, "Infeasible absolute calibration")
    return float(valid[required - 1])


def inspect(doc, key, block, cond, pos, slot, key_sha):
    require((doc["cohort"], doc["block"], doc["condition"], doc["slot"], doc["code_sha"], doc["key_sha"])
            == (key, block, cond, slot, PIN, key_sha), "Unexpected shard provenance")
    require([r["pos"] for r in doc["rows"]] == pos, "Unpaired or missing rows")
    for r in doc["rows"]:
        require(len(bytes.fromhex(r["rgb"])) == 32, "Missing RGB digest")
        for k in ("eligible", "sign_detected", "veto_triggered", "ecc_decoded"):
            require(type(r[k]) is bool, "Nonboolean verifier state")
        if r["eligible"]:
            require(r["sign_detected"] and r["ecc_decoded"] and not r["veto_triggered"]
                    and math.isfinite(r["semantic"]), "Inconsistent acceptance gate")
            vector(r, "full")
        else:
            require("profile" not in r and "semantic" not in r, "Ineligible score leaked")
    return doc["rows"]


def load(partial):
    data, files = {}, {}
    for slot in range(4):
        for key, block, cond, pos in scheduled(slot):
            f = ROOT / f"{key}_{block}_{cond}.json"
            if partial and not f.is_file():
                continue
            _, key_file = p.location(key, block)
            data[key, block, cond] = inspect(p.read(f), key, block, cond, pos, slot, p.digest(key_file))
            files[f.name] = p.digest(f)
    if not partial:
        require(set(files) == {f.name for f in ROOT.iterdir()}, "Unexpected extra files")
    return data, files


def original():
    """Reconstruct the two original Gate D operating points by block and position."""
    base = p.D / "confirm128"
    out = {}
    manifest = p.read(p.pin(p.D / "frozen_manifest.json",
        "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98"))
    for slot, sha in enumerate(MARKERS, 2):
        marker = p.read(p.pin(base / f"logs/GPU{slot}_ALL_DONE", sha))
        for i, block_hash in marker["blocks"].items():
            block = int(i)
            ledger = p.read(p.pin(base / f"block_{i}.json", block_hash))
            for r in ledger["rows"] + ledger["d1_other"] + ledger["pc_rows"]:
                if r.get("track", "plain_ddim50") != "plain_ddim50":
                    continue
                if "track" not in r and not r["condition"].startswith("pgd_"):
                    continue
                pos = r["pos"]
                require(r["block_id"] == block and 0 <= pos < 16 and
                        r["source_uid"] == manifest["cohorts"]["confirm128"][16 * block + pos]["uid"],
                        "Gate D identity mismatch")
                k = (r["condition"], r["arm"], r.get("point", "matched92"), block, pos)
                require(k not in out and r["post_pc_accept"] == (r["pre_pc_accept"] and not r["pc_flag"]),
                        "Duplicate or invalid Gate D row")
                out[k] = r
    return out


def counts(mask, flags):
    post = mask & ~flags
    return dict(pre=int(mask.sum()), post=int(post.sum()), flags=int(flags.sum()),
                by_block=post.reshape(8, 16).sum(1).tolist())


def exact_interval(deltas):
    """Percentile interval from all 8**8 ordered draws, collapsed to multiplicities."""
    require(len(deltas) == 8, "Expected 8 blocks")
    dist = Counter()
    for draw in combinations_with_replacement(range(8), 8):
        n = math.factorial(8)
        for size in Counter(draw).values():
            n //= math.factorial(size)
        dist[sum(int(deltas[i]) for i in draw)] += n
    require(sum(dist.values()) == 8**8, "Missing draws")
    def q(permille):
        s = 0
        for val in sorted(dist):
            s += dist[val]
            if 1000 * s >= permille * 8**8:
                return val / 8
    return q(25), q(975)


def contrast(a, b, divisor=16):
    diff = np.array(a) - np.array(b)
    lo, hi = exact_interval(diff)
    return {"block_deltas": diff.tolist(), "difference": float(diff.mean() / divisor),
            "interval": [lo / divisor, hi / divisor]}


def totals(rows, by_name):
    def summed(name):
        return np.sum([rows[c][name]["by_block"] for c in p.EDITS], 0)
    result = {}
    for name in by_name:
        block = summed(name)
        result[name] = {"post": int(block.sum()), "n": 1152, "by_block": block.tolist(),
                        "worst_post": min(rows[c][name]["post"] for c in p.EDITS)}
    return result


def evaluate(partial):
    data, hashes = load(partial)
    orig = original()
    def group(key, cond, n):
        return [x for b in range(n) for x in data[key, b, cond]]
    training = [x for c in ("clean", *p.EDITS) for x in group("C", c, 5)]
    negative = group("C", p.IMPRINT[0], 5)
    cal = group("cal", "clean", 1)
    require((len(training), len(negative), len(cal)) == (400, 40, 50), "Wrong cohort size")
    weights = {m: fit(training, negative, m) for m in MODELS}
    cut = {m: threshold(scores(cal, m, w)) for m, w in weights.items()}
    points, dev = {}, {}
    for c in ("clean", *p.EDITS):
        if ("cal", 0, c) in data:
            dev[c] = {m: int((scores(data["cal", 0, c], m, w) >= cut[m]).sum())
                      for m, w in weights.items()}
    for cond in p.CONDITIONS:
        if partial and not all(("D", b, cond) in data for b in range(8)):
            continue
        rows = group("D", cond, 8)
        def frozen(arm, point="matched92"):
            return [orig[cond, arm, point, b, i] for b in range(8) for i in range(16)]
        pc = np.array([r["pc_flag"] for r in frozen(p.ARM)])
        table = points[cond] = {}
        for label, arm in (("dct", p.ARM), ("appd", APPD)):
            for point in (("matched92",) if cond.startswith("pgd_") else ("matched92", "cal64_94")):
                ledger = frozen(arm, point)
                table[label + "_" + point] = counts(np.array([r["pre_pc_accept"] for r in ledger]),
                                                    np.array([r["pc_flag"] for r in ledger]))
        available = np.array([r["eligible"] for r in rows])
        for m, w in weights.items():
            decision = scores(rows, m, w) >= cut[m]
            table[m] = counts(decision, pc)
            # Four-state decision in this study: veto or semantic/PC failure is flagged.
            table[m]["forged"] = sum(int(r["sign_detected"] and
                (r["veto_triggered"] or (r["ecc_decoded"] and not (ok and not flag))))
                for r, ok, flag in zip(rows, decision, pc))
        table["eligibility_ceiling"] = counts(available, pc)
        replayed = scores(rows, "semantic", weights["semantic"]) >= 0.2959440763523455
        table["matched92_pre_disagreements"] = int(np.count_nonzero(
            replayed != np.array([r["pre_pc_accept"] for r in frozen(p.ARM)])))
    stats = {}
    if set(p.EDITS) <= points.keys():
        points["dist9"] = totals(points, [*MODELS, "eligibility_ceiling", "dct_matched92", "appd_matched92",
                                            "appd_cal64_94", "dct_cal64_94"])
    for cond in ("clean", "sibling_imprint_s150", "cross_imprint_s150", "dist9"):
        if cond in points:
            table = points[cond]
            stats[cond] = {m: contrast(table["partial"]["by_block"], table[m]["by_block"],
                                       144 if cond == "dist9" else 16)
                           for m in ("semantic", "appd_matched92", "endpoint", "unkeyed")}
    return dict(scope="retrospective", partial=partial, cutoffs=cut, calibration=dev,
                fitted_weights={k: v.tolist() for k, v in weights.items()},
                results=points, partial_minus=stats, files=hashes, analysis_sha=p.digest(Path(__file__)),
                probe_sha=PIN, schedule_sha=p.digest(Path(__file__).with_name("schedule.py")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.partial), allow_nan=False, indent=2))
