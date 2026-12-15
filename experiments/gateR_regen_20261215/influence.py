"""Delete one complete development source and evaluate all matched score frontiers."""
from fractions import Fraction as F
from pathlib import Path
import sys
import json
import numpy as np
import utility as u
from utility import ensure,moments

HERE=Path(__file__).resolve().parent


def permissible(good,bad):
    s=u.interval(good,bad)
    if s is None:
        return None
    return F(s["lo"]),F(s["hi"])


def max_train(good,bad,dev):
    """Some developer max is above all test normals while strictly below both targets."""
    interval=permissible(good+dev,bad)
    if not interval:
        return None
    for pt in dev:
        left,right=interval
        for p in good:
            a,b=pt[0]-p[0],pt[1]-p[1]
            if a==b and b<0:
                left,right=F(1),F(0)
                break
            if a>b:
                left=max(left,-b/(a-b))
            if a<b:
                right=min(right,b/(b-a))
        if left<=right:
            mid=(left+right)/2
            score=lambda z:mid*z[0]+(1-mid)*z[1]
            if max(map(score,good))<=max(map(score,dev))<min(map(score,bad)):
                return str(mid)
    return None


def audit(x,l,g,f,d):
    cols=x.shape[-1]
    lo=np.zeros(cols)
    hi=np.ones(cols)
    # All pairwise comparisons for nonnegative weights. The first coordinate L is fixed
    # across paths; the second can change with the deleted development source.
    upper=np.max(x[:,g,:],axis=0)
    lower=np.min(x[:,f,:],axis=0)
    a=l[f,None]-l[g][None,:]
    b=lower[:,None,:]-upper[None,:,:]
    den=a[:,:,None]-b
    root=np.divide(-b,den,out=np.zeros_like(b),where=den!=0)
    lo=np.maximum(lo,np.where(den>0,root,-np.inf).max((0,1)))
    hi=np.minimum(hi,np.where(den<0,root,np.inf).min((0,1)))
    valid=(hi>lo)&~((den==0)&(b<=0)).any((0,1))
    def rat(t):
        return F(float(t))
    def points(j,mask,values):
        return [(rat(k),rat(q)) for k,q in zip(l[mask],values[:,j],strict=True)]
    def inspect(j):
        good=points(j,g,upper)
        bad=points(j,f,lower)
        pairs=permissible(good,bad)
        ensure((pairs is not None)==bool(valid[j]),"Floating comparisons")
        train_upper=np.max(x[:,d,:],axis=0)
        dev=points(j,d,train_upper)
        all_possible=permissible(good+dev,bad)
        winner=max_train(good,bad,dev) if all_possible else None
        return dict(interval=list(map(str,pairs)) if pairs else None,
                    protect_development=list(map(str,all_possible)) if all_possible else None,
                    developer_cut=winner)
    info=inspect(0)
    if np.any(np.abs(hi-lo)<1e-9):
        for j in np.flatnonzero(np.abs(hi-lo)<1e-9):
            inspect(j)
    outputs=[inspect(int(j)) for j in np.flatnonzero(valid) if j!=0]
    ensure(len(outputs)==int(np.sum(valid[1:])),"Success count")
    return dict(real=info,random_possible=len(outputs),random_also_dev=sum(v["protect_development"] is not None for v in outputs),
                random_dev_cut=sum(v["developer_cut"] is not None for v in outputs))


def evaluate():
    rows,_=u.inputs()
    d=np.array([t["panel"]=="dev" for t in rows])
    ids=np.array([t["uid"] for t in rows])
    l=np.array([t["late"] for t in rows])
    f=np.array([t["condition"].startswith("reprompt") for t in rows])
    a=np.array([t["early"]>=0 and 0<=t["amplitude"]<=.003 for t in rows])
    g=a&~d&~f
    bad=a&~d&f
    ensure((int(g.sum()),int(bad.sum()))==(13,2),"Window")
    x=np.zeros((len(rows),513,4))
    for i,t in enumerate(rows):
        if "x" in t:
            x[i]=[t["x"],*t["random"]]
    blocks=[]
    out=[]
    shifted=[]
    held=[]
    for omit in [None,*np.unique(ids[d])]:
        use=d.copy() if omit is None else d&(ids!=omit)
        w=moments.a.weights(ids,use)
        q=moments.moments(x,w,2041)["quadratic"]
        def z(v):
            mu=w@v
            return (v-mu)/np.sqrt(w@((v-mu)**2))
        zsum=z(l)[:,None]+z(q)
        allowed=zsum<=zsum[use].max(0)
        achieved=allowed[g].all(0)&~allowed[bad].any(0)
        cv=audit(q[None],l,g,bad,use)
        if omit is not None:
            held.append(q[d&~use])
        out.append(dict(omit=None if omit is None else int(omit),available=cv,
                        fixed_rejected_normals=int((~allowed[g,0]).sum()),
                        fixed_missed=int(allowed[bad,0].sum()),
                        fixed_random=int(achieved[1:].sum())))
        blocks.append(q)
        shifted.append(achieved)
    q=np.stack(blocks)
    def fractional_weight_set(include):
        return audit(q,l,g|include,bad,d)
    all_fits=fractional_weight_set(np.zeros_like(g))
    with_active_dev=fractional_weight_set(a&d)
    heldout=q[0].copy()
    for j,k in enumerate(np.unique(ids[d])):
        heldout[d&(ids==k)]=held[j]
    alternate=q.copy()
    alternate[:,d]=heldout[None,d]
    heldout_max=audit(alternate,l,g,bad,d)
    return dict(folds=out,all_fits=all_fits,protect_dev_active=with_active_dev,
                heldout_development=heldout_max,all_fixed_random=int(np.all(shifted,axis=0)[1:].sum()))


if __name__=="__main__":
    obj=evaluate()
    with (HERE/"sensitivity.json").open("x",encoding="utf8") as fp:
        json.dump(obj,fp,allow_nan=False,indent=2)
        fp.write("\n")
    for r in obj["folds"]:
        stats=r["available"]
        print(r["omit"],r["fixed_rejected_normals"],r["fixed_missed"],r["fixed_random"],
            [round(float(F(x)),5) for x in stats["real"]["interval"] or []],
            stats["real"]["developer_cut"],stats["random_possible"])
    print(obj["all_fits"])
