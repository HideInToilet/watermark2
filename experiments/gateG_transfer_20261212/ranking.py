"""Compute decision rankings on the existing RGB replay. No image generation."""
from pathlib import Path
import json
import sys
import numpy as np

from freeze import F, HERE, check, digest, load, pin
import audit

GENUINE = ("clean", *audit.EDITS)
METHODS = ("spectrum","terminal_squared","quadratic","input","both_raw","partial_only","two_state",
           "trajectory","trajectory_unkeyed")


def features(z, method):
    z = np.asarray(z)
    check(z.shape == (7,22) and np.isfinite(z).all(), "Invalid profile")
    a,c,r = z[:,0], z[:,5], z[:,11]
    if method == "spectrum": return c
    if method == "terminal_squared": return np.r_[c, c*c]
    if method == "quadratic": return np.r_[c, np.outer(c,c)[np.triu_indices(7)]]
    if method == "input": return a
    if method == "both_raw": return np.r_[c,a]
    if method == "partial_only": return r
    if method == "two_state": return np.r_[c,r]
    if method == "trajectory": return z[:,[5,*range(11,16)]].ravel()
    if method == "trajectory_unkeyed": return z[:,[*range(6,11),*range(16,22)]].ravel()
    raise ValueError(method)


def training(data, method, omit=None):
    def collect(conds):
        return np.stack([features(x["profile"],method) for c in conds for b in range(5)
                         if b != omit for x in data["C",b,c] if x["eligible"]])
    return collect(GENUINE),collect(["sibling_imprint_s150"])


def fit(data, method, omit=None):
    pos,neg = training(data,method,omit)
    cov = (np.cov(pos.T)+np.cov(neg.T))/2
    scale = np.maximum(np.diag(cov),1e-12)**.5
    reg = cov / np.outer(scale,scale) + .1*np.eye(len(scale))
    return np.linalg.solve(reg,(pos.mean(0)-neg.mean(0))/scale)/scale


def kernel_ridge(data, method):
    """Gaussian kernel ridge regression with equal total weight per class."""
    pos,neg = training(data,method)
    raw = np.vstack([pos,neg])
    mean, scale = raw.mean(0),np.maximum(raw.std(0),1e-6)
    x = (raw-mean)/scale
    def kernel(u):
        sq = (u*u).sum(1)[:,None] + (x*x).sum(1) - 2*u@x.T
        return np.exp(-np.maximum(0.,sq)/x.shape[1])
    target = np.r_[np.ones(len(pos)), -np.ones(len(neg))]
    penalty = .001 * np.where(target>0,2*len(pos),2*len(neg))
    weights = np.linalg.solve(kernel(x)+np.diag(penalty),target)
    def score(row):
        u = (features(row["profile"],method)-mean)/scale
        return float(kernel(u[None])[0]@weights)
    return score


def compare(units, score, threshold):
    def read(r):
        if r["base"] and r["eligible"]:
            return score(r)
    positive, negative, paired = [], [], []
    failed = 0
    for i, rows in enumerate(units):
        genuine = []
        for k in GENUINE:
            r = rows[k]
            val = read(r)
            if val is not None:
                genuine.append(val)
                positive.append((i,k,val))
            elif r["base"]:
                failed += 1
        fake = read(rows["s150"])
        if fake is not None:
            negative.append((i,fake))
            if genuine:
                paired.append((i,min(genuine)-fake))
        elif rows["s150"]["base"]:
            raise ValueError("Missing accepted forgery score")
    check(negative and positive, "No eligible positives or negatives")
    ordered = sorted(x for _,_,x in positive)
    def at(cut):
        lost = [(i,k) for i,k,x in positive if x < cut]
        kept = [i for i,x in negative if x>=cut]
        return dict(loss=len(lost), lost_clean=sum(k=="clean" for i,k in lost),
                    lost_units=len({i for i,_ in lost}), survivors=len(kept), survivor_ids=kept)
    return dict(n_scored=len(ordered), forced_loss=failed, n_base_forgery=len(negative),
        n_paired=len(paired), separated=sum(x>0 for i,x in paired),
        violations=[i for i,x in paired if x<=0], fixed=at(threshold),
        loss_budget={str(k):at(ordered[k]) for k in (0,1,2,5,10) if k<len(ordered)},
        zero_survivor_loss=at(float(np.nextafter(max(x for i,x in negative),np.inf))),
        global_gap=ordered[0]-max(x for i,x in negative))


def main(count):
    pin(F/"carrier_only.py","42ccee4f879848ea8ae170f216fc3160c3a95dd9ce6e2a35a717bd2c8c911bcf")
    sys.path.insert(0,str(F))
    import audit_veto as av
    import evaluate as e
    d, files = e.load(False)
    check(files == load(F/"results.json","3f9b9740eb3ce198da1cafd2486ed589fc37d7cfae64ed83b21761f8db509088")["files"],"DCT provenance")
    data, files = av.spatial(False)
    original = load(F/"appd_veto.json","c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39")
    check(files == original["files"],"AppD provenance")
    plan = load(HERE/"plan.json",audit.PLAN)
    cohorts = {"D":[{} for _ in range(128)],"G":[]}
    for k in (*GENUINE,"s150"):
        c = k if k!="s150" else "sibling_imprint_s150"
        bits = int(original["results"][c]["base"]["mask"],16)
        for i,u in enumerate(cohorts["D"]):
            u[k]=dict(data["D",i//16,c][i%16],base=bool((bits>>(127-i))&1))
    import screen
    units = list(range(20)) if count==20 else [*range(21),22,23]
    hashes={}
    for i in units:
        row,_,_ = screen.unit(i,plan)
        path = screen.ROOT/"confirm"/str(i)/"result.json"
        hashes[i] = row["sha"]
        cohorts["G"].append(load(path,row["sha"])["rows"])
    def assess(score):
        cal = [score(x) for x in d["cal",0,"clean"] if x["eligible"]]
        check(len(cal)==50 and all(np.isfinite(cal)), "Source calibration incomplete")
        return dict(source_cut=min(cal), **{k:compare(v,score,min(cal)) for k,v in cohorts.items()})
    results, sensitivity = {}, {}
    for m in METHODS:
        w = fit(d,m)
        def evaluate_weights(vec):
            return assess(lambda x: float(features(x["profile"],m)@vec))
        results[m] = dict(dim=len(w), weights=w.tolist(), **evaluate_weights(w))
        if m in plan["rule"]["readouts"]:
            cfg = plan["rule"]["readouts"][m]
            check(np.allclose(w,cfg["coefficients"],rtol=1e-11,atol=1e-9) and
                  np.isclose(results[m]["source_cut"],cfg["source_min"],rtol=1e-11,atol=1e-9),"Locked readout drift")
        if m in ("spectrum","two_state"):
            sensitivity[m] = [evaluate_weights(fit(d,m,b)) for b in range(5)]
            results[m+"_rbf"] = dict(dim=len(w), **assess(kernel_ridge(d,m)))
    return dict(scope="exploratory", script=digest(Path(__file__)),plan=audit.PLAN,
                source_hashes=hashes, local_to_plan=units, results=results, omitted_training_block=sensitivity)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--count",type=int,choices=(20,23),required=True)
    print(json.dumps(main(parser.parse_args().count),indent=2,allow_nan=False))
