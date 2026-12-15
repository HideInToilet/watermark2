"""Sharp finite-sample losses for contractions supported by development forgery directions."""
from fractions import Fraction as R
from pathlib import Path
import json
import numpy as np

import axis
from axis import GOALS, require, positive_definite, metric

HERE=Path(__file__).resolve().parent
DEV=[(150,"reprompt_sd15"),(160,"reprompt_sd15"),(60,"reprompt_sd15")]
# Achievability witnesses are read in the archived, pre-normalization development basis.
COEFFS={"original":[[342,3046,-244],[830,-3188,-1320]],
        "batch8":[[-1803,-1843,202],[1435,2147,262]],
        "fp32":[[167,-1705,-3889],[273,2467,2123]]}
# Each disjoint pair has at least one unavoidable loss under the batch-8 combined target.
PAIRS=[[(97686,"blur3"),(523870,"clean")],[(237511,"clean"),(7398,"clean")]]
WEIGHTS=[(60,40),(70,30)]


def certificate(rows,path,mode):
    x,var,_=metric(rows,path,mode)
    cal=[(r["uid"],r["condition"]) for r in rows if r["panel"]=="dev" and "reprompt" not in r["condition"]]
    train=[(r["uid"],r["condition"]) for r in rows if r["panel"]=="dev" and "reprompt" in r["condition"]]
    require(train==DEV and len(cal)==23,"Development")
    target=GOALS[-1]
    def dot(u,v):
        return sum(a*b/s for a,b,s in zip(u,v,var,strict=True))
    cols=range(3)
    gram=[[dot(x[i],x[j]) for j in DEV] for i in DEV]
    require(positive_definite(gram),"Independent training directions")
    proj={k:[dot(x[i],z) for i in DEV] for k,z in x.items()}
    norm={k:dot(v,v) for k,v in x.items()}
    def solve(b):
        mat=[r[:]+[t] for r,t in zip(gram,b)]
        for i in cols:
            require(mat[i][i]>0,"Gram pivot")
            mat[i]=[t/mat[i][i] for t in mat[i]]
            for j in cols:
                if j!=i:
                    mat[j]=[u-mat[j][i]*v for u,v in zip(mat[j],mat[i])]
        return [r[-1] for r in mat]
    def residual(k):
        return norm[k]-sum(u*v for u,v in zip(proj[k],solve(proj[k])))
    floor={k:residual(k) for k in GOALS}
    require(floor[target]>max(norm[k] for k in GOALS[:-1]),"Largest target")
    def incompatible(keys,weights):
        require(len(keys)==len(weights) and min(weights)>0 and sum(weights)==100,"Distribution")
        def avg(func):
            return sum(R(w,100)*func(k) for k,w in zip(keys,weights))
        gap=norm[target]-avg(lambda k:norm[k])
        if gap<=0:
            return False
        mat=[[gap*gram[i][j]-proj[target][i]*proj[target][j]
            +avg(lambda k:proj[k][i]*proj[k][j]) for j in cols] for i in cols]
        return positive_definite(mat)
    out={}
    for group in ("transfer","both"):
        both=group=="both"
        n=[(r["uid"],r["condition"]) for r in rows if
            (r["panel"]=="transfer" or (both and r["panel"]=="test")) and
            r["H"] and "reprompt" not in r["condition"]]
        require(len(n)==(47 if both else 19),"Normal queries")
        singles=[k for k in n if incompatible([k],[100])]
        pairs=[]
        used=set(singles)
        if path=="batch8" and both:
            for wi,keys in zip(WEIGHTS,PAIRS):
                require(set(keys).issubset(n) and not set(keys)&used and incompatible(keys,wi),"Conflict pair")
                pairs.append(dict(points=[list(k) for k in keys],weights=list(wi)))
                used.update(keys)
        coeff=COEFFS[path][int(both)]
        w=[sum(c*x[i][j] for i,c in zip(DEV,coeff)) for j in range(8)]
        def distance(k):
            return norm[k]-dot(x[k],w)**2/dot(w,w)
        ceiling=max(distance(k) for k in (GOALS if both else GOALS[1:]))
        lost=[k for k in n if distance(k)<=ceiling]
        next_score=min(distance(k) for k in n if k not in lost)
        require(ceiling==distance(target) and len(lost)==len(singles)+len(pairs),"Sharpness")
        require(set(singles).issubset(lost) and next_score>ceiling,"Matching lower bound")
        out[group]=dict(normal=len(n),norm_bound=sum(norm[k]<=floor[target] for k in n),
             forced_individually=[list(k) for k in singles],incompatible_pairs=pairs,
             minimum=len(lost),example_lost=[list(k) for k in lost],coeff=coeff,
             max_target=float(ceiling),next_normal=float(next_score),example_cut=float((next_score+ceiling)/2))
    angle=lambda r:float(np.degrees(np.arcsin(np.sqrt(float(r)))))
    center_angle=angle(floor[target]/norm[target])
    normal_radius=angle(min(norm[i] for i in cal)/norm[target])
    return dict(target_span_angle_deg=center_angle,minimum_axis_tilt_deg=center_angle-normal_radius,
        targets=[dict(query=list(k),norm2=float(norm[k]),floor=float(floor[k]),
          forced_dev_normals=sum(norm[i]<=floor[k] for i in cal)) for k in GOALS],
          smallest_dev_norm=float(min(norm[i] for i in cal)),panels=out)

def reference(rows,kind):
    # Continuous necessary test for every target, plus a single constructive full-span test.
    from subspace import controls,BANKS
    uid=np.array([r["uid"] for r in rows])
    group=np.array([r["panel"] for r in rows])
    h=np.array([r["H"] for r in rows])
    f=np.array(["reprompt" in r["condition"] for r in rows])
    d=group=="dev"
    wn=axis.matched.a.weights(uid,d&~f)
    bank=controls(rows,kind)
    mu=np.einsum("i,ijk->jk",wn,bank)
    z=(bank-mu)/np.sqrt(np.einsum("i,ijk->jk",wn,(bank-mu)**2))
    y=z[d&f].transpose(1,0,2)
    _,s,vt=np.linalg.svd(y,full_matrices=False)
    require(s.min()>1e-8,"Rank")
    coord=np.einsum("ijk,jlk->ijl",z,vt)
    norm=(z*z).sum(2)
    mass=(coord*coord).sum(2)
    residual=norm-mass
    check={}
    for label,g in (("transfer",group=="transfer"),("both",~d)):
        n=g&~f&h
        targets=g&f&h
        impossible=np.zeros_like(norm[n],dtype=bool)
        for j in np.flatnonzero(targets):
            A=mass[j];B=mass[n]
            C=np.einsum("ijk,jk->ij",coord[n],coord[j])
            eigen=.5*(A-B+np.sqrt(np.maximum(0,(A+B)**2-4*C*C)))
            gap=norm[n]-norm[j]+eigen
            require(np.min(np.abs(gap))>1.e-10,"Numerical tie")
            impossible|=gap<0
        forced=impossible.sum(0)
        full=(residual[n]<=residual[targets].max(0)).sum(0)
        require(np.all(full>=forced),"Control lower bound")
        check[label]=dict(individual=int(forced[0]),full_span=int(full[0]),
             banks={k:dict(unavoidable_some_loss=int(np.sum(forced[m]>0)),
                          individualized_lower_median=float(np.median(forced[m])),
                          full_span_zero_after_moving_cut=int(np.sum(full[m]==0))) for k,m in BANKS.items()})
    return check


def compute(rows=None):
    if rows is None:
        rows=axis.matched.collect()
    results={}
    for k in axis.matched.KINDS:
        cases={}
        for mode in ("exact_binary_inputs","exact_decimal_inputs","standardized_binary64"):
            r=certificate(rows,k,mode)
            if cases:
                for panel,t in r["panels"].items():
                    for key in ("minimum","forced_individually","example_lost"):
                        require(t[key]==cases["exact_binary_inputs"]["panels"][panel][key],"Representation change")
            cases[mode]=r
        ref=reference(rows,k)
        for g,t in ref.items():
            require(t["individual"]==len(cases["exact_binary_inputs"]["panels"][g]["forced_individually"]),"Dual")
        results[k]=dict(proof=cases,reference=ref)
    return results


if __name__=="__main__":
    result=compute()
    with (HERE/"span.json").open("w",encoding="utf8",newline="\n") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    for k,t in result.items():
        print(k,[(p,x["minimum"],x["max_target"],x["next_normal"]) for p,x in t["proof"]["exact_binary_inputs"]["panels"].items()])
        print(t["reference"]["transfer"]["banks"])
