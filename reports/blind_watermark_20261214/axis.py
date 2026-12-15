"""Exact finite-sample minima over ALL axes and cutoffs of low perpendicular energy.

The lower bound uses two targets or a positive-definite matrix.
Integer directions are constructive witnesses only, chosen with labels.
"""
from fractions import Fraction as R
from pathlib import Path
from collections import Counter
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/"experiments"/"gateP_matched_20261215"
sys.path.insert(0,str(P))
import evaluate as matched

# Integer vectors in centered raw coordinates. The metric divides by variances.
WITNESSES={
    "original":[[-5620,5297,-372,478,4705,-7976,-2909,-2389],
                [-4963,5654,1169,-31,4252,-8109,-3111,-2873]],
    "batch8":[[-6029,6418,120,1265,1672,-7355,-3886,-1787],
              [5167,-7602,-879,714,-1997,5201,5075,792]],
    "fp32":[[-7436,6215,529,6657,1833,-6509,-1882,-1350],
            [6343,-5991,-4149,-3837,-1288,6177,3600,2590]]
}
GOALS=[(237511,"reprompt_sd15"),(261596,"reprompt_sd21"),(261596,"reprompt_sd15")]


def require(ok,label):
    if not ok:
        raise ValueError(label)


def positive_definite(mat):
    """Exact LDL via Schur complements. A failed leading pivot is a failed witness."""
    a=[list(row) for row in mat]
    n=len(a)
    for i in range(n):
        for j in range(n):
            require(a[i][j]==a[j][i],"Symmetry")
        if a[i][i]<=0:
            return False
        for j in range(i+1,n):
            for k in range(i+1,n):
                a[j][k]-=a[i][j]*a[i][k]/a[i][i]
    return True


def metric(rows,path,mode):
    # Exact rational input and calibration in raw coordinates, with no square root.
    ids=[(r["uid"],r["condition"]) for r in rows]
    dev=[i for i,r in enumerate(rows) if r["panel"]=="dev" and "reprompt" not in r["condition"]]
    counts=Counter(ids[i][0] for i in dev)
    w=[R(1,len(counts)*counts[ids[i][0]]) for i in dev]
    require(len(dev)==23 and sum(w)==1 and len(set(ids))==len(rows),"Calibration")
    vals=[r[path]["code"] for r in rows]
    cols=range(8)
    if mode=="standardized_binary64":
        a=np.asarray(vals)
        wn=matched.a.weights(np.array([k[0] for k in ids]),np.isin(np.arange(len(rows)),dev))
        mu=np.einsum("i,ij->j",wn,a)
        sd=np.sqrt(np.einsum("i,ij->j",wn,(a-mu)**2))
        z=(a-mu)/sd
        return {id_:list(map(R,v)) for id_,v in zip(ids,z,strict=True)},[R(1)]*8,list(map(R,sd))
    to_rational=R if mode=="exact_binary_inputs" else lambda t:R(str(t))
    a=[list(map(to_rational,v)) for v in vals]
    mu=[sum(b*a[i][j] for i,b in zip(dev,w)) for j in cols]
    x=[[v[j]-mu[j] for j in cols] for v in a]
    var=[sum(b*x[i][j]**2 for i,b in zip(dev,w)) for j in cols]
    require(min(var)>R(1,10**16),"Scale floor")
    return dict(zip(ids,x,strict=True)),var,[R(1)]*8


def proof(vectors,var,scale,keys,path,pooled):
    cols=range(8)
    def dot(x,y):
        return sum(x[j]*y[j]/var[j] for j in cols)
    targets=GOALS if pooled else GOALS[1:]
    a,b=[vectors[t] for t in GOALS[1:]]
    A,B,C=dot(a,a),dot(b,b),dot(a,b)
    bound=(A*B-C*C)/(A+B+2*abs(C))
    require(bound>0,"Degenerate pair")
    direction=[R(k)/s for k,s in zip(WITNESSES[path][int(pooled)],scale,strict=True)]
    def perpendicular(x):
        return dot(x,x)-dot(x,direction)**2/dot(direction,direction)
    ceiling=max(perpendicular(vectors[t]) for t in targets)
    forced=[]
    spared=[]
    for key in sorted(keys):
        x=vectors[key]
        score=perpendicular(x)
        if score>ceiling:
            spared.append(score)
            continue
        # Each lost normal must be lost for EVERY direction. If the easy pair
        # bound fails, use a rational weighted sum of target quadratic forms.
        norm=dot(x,x)
        weights=None
        if norm>bound:
            weights=[0,58,42] if not pooled else [52,26,22]
            weights=weights if pooled else weights[1:]
            require(sum(weights)==100 and min(weights)>=0,"Dual weights")
            v=[vectors[t] for t in targets]
            def avg(fn):
                return sum(R(c,100)*fn(y) for c,y in zip(weights,v,strict=True))
            d=avg(lambda y:dot(y,y))-norm
            mat=[[(d*var[j] if j==k else 0)+x[j]*x[k]-avg(lambda y:y[j]*y[k])
                 for k in cols] for j in cols]
            require(positive_definite(mat),("No matching lower bound",key,path))
        forced.append(dict(uid=key[0],condition=key[1],norm2=float(norm),
                           proof="pair" if weights is None else "positive_definite",weights=weights))
    next_score=min(spared)
    gap=next_score-ceiling
    require(gap>0 and len(spared)+len(forced)==len(keys),"Strict upper bound")
    return dict(normal=len(keys),targets=len(targets),pair_norms=[float(A),float(B)],
                pair_dot=float(C),pair_cosine=float(C)/np.sqrt(float(A*B)),
                universal_pair_bound=float(bound),min_loss=len(forced),unavoidable=forced,
                raw_axis=WITNESSES[path][int(pooled)],witness_target_max=float(ceiling),
                witness_normal_next=float(next_score),witness_cut=float((next_score+ceiling)/2))

def compute(rows=None):
    if rows is None:
        rows=matched.collect()
    outcome={}
    for p in matched.KINDS:
        check=[r for r in rows if r["panel"]!="dev" and r[p]["H"]]
        attacks={(r["uid"],r["condition"]) for r in check if "reprompt" in r["condition"]}
        require(attacks==set(GOALS),"Target set")
        result={}
        for mode in ("exact_binary_inputs","exact_decimal_inputs","standardized_binary64"):
            x,var,scale=metric(rows,p,mode)
            cases={}
            for subset in ("transfer","both"):
                pool=subset=="both"
                normals={(r["uid"],r["condition"]) for r in check if (pool or r["panel"]=="transfer")
                          and "reprompt" not in r["condition"]}
                require(len(normals)==(47 if pool else 19),"Normal count")
                cases[subset]=proof(x,var,scale,normals,p,pool)
                if result:
                    def names(case):
                        return [(n["uid"],n["condition"],n["proof"]) for n in case["unavoidable"]]
                    require(names(cases[subset])==names(result["exact_binary_inputs"][subset]),"Input dependence")
            result[mode]=cases
        outcome[p]=result
    return outcome


if __name__=="__main__":
    out=compute()
    with (HERE/"axis.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
        f.write("\n")
    for path,value in out.items():
        for group,t in value["exact_binary_inputs"].items():
            print(path,group,t["min_loss"],t["normal"],t["universal_pair_bound"],
                  t["witness_target_max"],t["witness_normal_next"])
