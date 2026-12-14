"""Exact ranks and affine separation checks on frozen paired geometry measurements."""
from itertools import combinations
import json
from math import isfinite
from pathlib import Path

from freeze import HERE,check,digest,load
from geometry_probe import CONDITIONS, GEOMETRY, SCREEN
import audit
import two_state

METHODS = ("gcos","lspd","two_state")
GENUINE = CONDITIONS[:-1]


def compare(pos,neg):
    check(bool(pos) and bool(neg) and all(map(isfinite,pos+neg)), "Invalid rank input")
    return dict(auc=sum((x>y)+.5*(x==y) for x in pos for y in neg)/(len(pos)*len(neg)),
                gap=min(pos)-max(neg),survive=sum(y>=min(pos) for y in neg))


def witness(points,test):
    """Find a strictly interior triangle witness with the largest minimum weight."""
    best = None
    x,y = test
    for ids in combinations(points,3):
        (a,b),(c,d),(e,f) = [points[t] for t in ids]
        det = (a-e)*(d-f)-(b-f)*(c-e)
        if abs(det)<1.e-10:
            continue
        u = ((x-e)*(d-f)-(y-f)*(c-e))/det
        v = ((a-e)*(y-f)-(b-f)*(x-e))/det
        weights = [u,v,1.-u-v]
        if min(weights)>1.e-6 and (best is None or min(weights)>min(best["weights"])):
            best = dict(ids=list(ids),weights=weights)
    return best


def panel(rows,mode):
    positives = [r for r in rows if r["condition"] in GENUINE]
    negatives = [r for r in rows if r["condition"]=="s150"]
    check(positives and negatives, "No comparable observations")
    def xy(r):
        return r[mode]["gcos"],r[mode]["lspd"]
    points = {str(r["index"])+"_"+r["condition"]:xy(r) for r in positives}
    interior = {}
    dominated = {}
    for r in negatives:
        x,y = xy(r)
        j = str(r["index"])
        proof = witness(points,(x,y))
        if proof:
            interior[j] = proof
        easier = [k for k,(a,b) in points.items() if x>=a and y<=b]
        if easier:
            dominated[j] = easier[0]
    summary = {}
    for metric in METHODS:
        def score(r):
            return (-1 if metric=="lspd" else 1)*r[mode][metric]
        neg = [score(r) for r in negatives]
        pos = [score(r) for r in positives]
        summary[metric] = compare(pos,neg)
        summary[metric]["by_condition"] = {
            c:compare([score(r) for r in positives if r["condition"]==c],neg) for c in GENUINE}
    return dict(genuine=len(positives),forged=len(negatives),scores=summary,interior=interior,dominated=dominated)


def analyze(data):
    check(data["script"]==digest(HERE/"geometry_probe.py") and data["plan"]==audit.PLAN and
          data["geometry"]==GEOMETRY and data["screen"]==SCREEN, "Provenance drift")
    units = load(HERE/"screen23.json",SCREEN)["units"]
    rows = data["rows"]
    check([(r["index"],r["condition"]) for r in rows]==[(i,c) for i in range(8) for c in CONDITIONS],
          "Expected all 32 images")
    deviations = []
    for r in rows:
        unit = units[r["index"]]
        d = unit["decisions"][r["condition"]]
        check(r["source_sha"]==unit["sha"] and r["base"]==d["base"] and len(bytes.fromhex(r["rgb"]))==32,
              "Source or baseline mismatch")
        check(r["verdict_match"] and (r["blind"] is None)==(r["reference_score"] is None),
              "Inversion changed eligibility or semantic verdict")
        for v in (r["actual"],r["blind"]):
            if v is None:
                continue
            check(set(v)==set(METHODS) and all(map(isfinite,v.values())) and
                  -1<=v["gcos"]<=1 and v["lspd"]>=0, "Bad metric")
        if r["blind"] is not None:
            score = r["blind"]["two_state"]
            deviations.append(abs(score-r["reference_score"]))
            check((r["base"] and score>=two_state.CUTOFF)==d["source_only"],"Decision changed")
        else:
            check(not d["base"],"A positive requires a blind template")
    common = [r for r in rows if r["blind"] is not None]
    base = [r for r in rows if r["base"]]
    return dict(input_sha=digest(HERE/"geometry8.json"),script=digest(Path(__file__)),
                missing=[[r["index"],r["condition"]] for r in rows if r["blind"] is None],
                max_score_drift=max(deviations),actual_all=panel(rows,"actual"),
                actual_common=panel(common,"actual"),blind_common=panel(common,"blind"),
                actual_base=panel(base,"actual"),blind_base=panel(base,"blind"))


if __name__=="__main__":
    data = json.loads((HERE/"geometry8.json").read_bytes())
    summary = analyze(data)
    with (HERE/"geometry_summary.json").open("x") as f:
        json.dump(summary,f,allow_nan=False,indent=2)
