"""Spectral replay of all labeled threshold frontiers for the paired Gaussian frames."""
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
from math import comb
import json
import numpy as np

import quadratic as q
from quadratic import check

HERE=Path(__file__).resolve().parent
PIN="856bfa88159f906052b9d8b913301c65ee13699d9b48edc2e055b2c854c58c02"
EPS=1.e-8


def coefficients(W,phi,y,dev,weight):
    """Numerators and denominator in Bernstein form for s=lambda/mean(eigenvalue), x=s/(1+s)."""
    b,n,d=W.shape
    root=np.sqrt(weight[dev])[None,:,None]
    tr=y[dev][None,:,None]*root
    training=W[:,dev]*root
    basis=np.linalg.pinv(training)
    L=(W@(basis@tr))[:,:,0]
    R=phi-W@(basis@(phi[:,dev]*root))
    U,S,B=np.linalg.svd(R[:,dev]*root,full_matrices=False)
    r=int(dev.sum())-d
    check(np.max(S[:,r]/S[:,r-1])<1.e-9,"Spectral rank")
    U=U[:,:,:r]
    S=S[:,:r]
    B=B[:,:r]
    amplitudes=(R@B.transpose(0,2,1))*((U.transpose(0,2,1)@tr)[:,:,0]/S)[:,None,:]
    ratio=S**2/np.mean(S**2,axis=1)[:,None]
    numer=L[:,:,None]
    den=np.ones((b,1,1))
    for k in range(r):
        g=ratio[:,None,None,k]
        nt=np.zeros((b,n,k+2))
        dt=np.zeros((b,1,k+2))
        nt[:,:,:-1]=g*(numer+amplitudes[:,:,k,None]*den)
        nt[:,:,1:]+=numer
        dt[:,:,:-1]=g*den
        dt[:,:,1:]+=den
        numer=nt/(1+g)
        den=dt/(1+g)
    check(np.all(den>0) and np.max(np.abs(den.sum(axis=2)-1))<1.e-10,"Positive scale")
    norm=np.array([comb(r,i) for i in range(r+1)])
    points=dict(minimum=numer[:,:,0]/den[:,:,0],linear=numer[:,:,-1]/den[:,:,-1],
                ridge=numer.sum(axis=2)/den.sum(axis=2))
    return np.concatenate((numer,den),axis=1)/norm,points


@lru_cache(None)
def split_matrix(d):
    left=np.zeros((d+1,d+1))
    for j in range(d+1):
        for i in range(j+1):
            left[i,j]=comb(j,i)*2.**(-j)
    return left,left[::-1,::-1].copy()


def frontier(A,normal,targets,cal,eps=EPS):
    """Uniform upper and lower counts. A limit on depth reports ambiguity instead of guessing."""
    left,right=split_matrix(A.shape[1]-1)
    ordered=A[np.r_[normal,targets,cal,len(A)-1]]
    n,m=len(normal),len(targets)
    todo=[(0,0,ordered)]
    best=n+1
    witness=None
    fixed=False
    unresolved=0
    nodes=0
    while todo:
        dep,k,Z=todo.pop()
        nodes+=1
        values=Z[:-1]/Z[-1:]
        good=values[:n]
        bad=values[n:n+m]
        train=values[n+m:]
        for p,i in [(0,k),(-1,k+1)]:
            cut=bad[:,p].min()
            loss=int(np.sum(good[:,p]>=cut-eps))
            if loss<best:
                best=loss
                witness=[i,2**dep-i]
            if loss==0:
                t=train[:,p].max()
                if good[:,p].max()+eps<t<cut-eps:
                    fixed=True
                    break
        if fixed:
            break
        forced=np.any(np.all(good[:,None,:]>bad[None,:,:]+eps,axis=2),axis=1)
        lower=int(forced.sum())
        if lower>0 and lower>=best:
            continue
        if best==0 and (np.any(np.all(train[:,None,:]>bad[None,:,:]+eps,axis=2)) or
                        np.any(np.all(good>np.max(train,axis=0)+eps,axis=1))):
            continue
        if dep==48 or nodes>10000:
            unresolved+=1
            if nodes>10000:
                break
            continue
        todo.extend([(dep+1,2*k+1,Z@right),(dep+1,2*k,Z@left)])
    return dict(minimum=best,fixed=bool(fixed),resolved=bool(fixed or unresolved==0),nodes=nodes,witness=witness)


def ambiguity(R,coef,pred,dev,targets,hold):
    """Smallest quadratic-norm change allowing the specified changes to held scores."""
    A=R[dev|hold]
    _,s,V=np.linalg.svd(A,full_matrices=True)
    rank=len(s[s>s[0]*1.e-9])
    B=V[rank:].T
    M=R[targets]@B
    directions=np.linalg.pinv(M)
    norm=np.linalg.norm(coef)
    deltas=[B@directions@(goal-pred[targets]) for goal in (1.,-1.)]
    _,sing,V2=np.linalg.svd(M,full_matrices=True)
    blind=B@V2[-1]
    check(len(sing)==targets.sum()<B.shape[1] and sing[-1]>1.e-8,"Free directions")
    magnitudes=np.array([np.linalg.norm(x) for x in deltas])
    common=magnitudes.max()
    errors=[]
    for sign,v,length in zip((1.,-1.),deltas,magnitudes,strict=True):
        correction=v+np.sqrt(max(0.,common**2-length**2))*blind
        errors.extend([np.max(abs(A@correction)),np.max(abs((R@correction+pred)[targets]-sign)),
                       abs(np.linalg.norm(coef+correction)-np.hypot(norm,common))])
    check(max(errors)<1.e-8,"Equal-norm construction")
    return dict(rank=rank,unused=int(B.shape[1]-targets.sum()),sigma_min=float(sing[-1]),
                base_norm=float(norm),max_error=float(max(errors)),plus_ratio=float(magnitudes[0]/norm),
                minus_ratio=float(magnitudes[1]/norm),equal_norm_ratio=float(np.hypot(norm,common)/norm))

def evaluate(data,exact,key,frame):
    rows,uid,panels,fake=data
    W=q.design(*data,frame,key)
    x=q.quadratic(W[:,:,5:])
    y=fake.astype(float)
    dev=panels["dev"]
    weights=q.balance(uid,fake,dev)
    coeff,points=coefficients(W,x,y,dev,weights)
    ref,_,_,fit,res=q.fit(W,x,y,dev,weights)
    error=max(float(np.max(abs(a-ref[k]))) for k,a in points.items())
    check(error<EPS/10,"Numeric replay")
    unobserved=panels["both"]&fake
    diagnostic={k:ambiguity(res[0],fit["minimum"][0],ref["minimum"][0],dev,unobserved,h)
                for k,h in (("training",np.zeros_like(dev)),("new_normals",panels["transfer"]&~fake))}
    cal=np.flatnonzero(dev&~fake)
    reports={}
    for label in ("test","transfer","both"):
        good=np.flatnonzero(panels[label]&~fake)
        targets=np.flatnonzero(panels[label]&fake)
        def one(a):
            return frontier(a,good,targets,cal)
        actual=one(coeff[0])
        proof=exact["panels"][label]
        check(actual["resolved"] and actual["minimum"]==proof["minimum"] and
              actual["fixed"]==proof.get("development_cut",{}).get("feasible",False),"Exact comparison")
        runs=[one(a) for a in coeff[1:]]
        hits=[r["minimum"] for r in runs if r["resolved"]]
        reports[label]=dict(actual=actual,random_unknown=512-len(hits),
            random_at_most_real=sum(h<=actual["minimum"] for h in hits),
            random_no_loss=hits.count(0),random_development=sum(r["fixed"] for r in runs),
            random_hist=np.bincount(hits,minlength=len(good)+1).tolist(),
            random_minima=[r["minimum"] if r["resolved"] else None for r in runs],
            random_fixed_ids=[i for i,r in enumerate(runs) if r["fixed"]],
            max_nodes=max(r["nodes"] for r in runs))
    return dict(max_difference=error,nullspace=diagnostic,panels=reports)


def compute(data=None):
    check(sha256((HERE/"ridge_controls_protocol.md").read_bytes()).hexdigest()==PIN,"Plan hash")
    obs=json.loads((HERE/"ridge.json").read_bytes())["paths"]
    data=q.inputs() if data is None else data
    out={}
    for k in q.SETTINGS:
        out[k]={}
        for source in q.PATHS:
            item=evaluate(data,obs[k][source],k,source)
            out[k][source]=item
            print(k,source,item["max_difference"],
                  [(s["actual"]["minimum"],s["random_unknown"],s["random_no_loss"],s["random_development"],
                    s["random_at_most_real"]) for s in item["panels"].values()],flush=True)
    return dict(protocol=PIN,tolerance=EPS,paths=out)


if __name__=="__main__":
    result=compute()
    with (HERE/"ridge_controls.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,allow_nan=False,separators=(",",":"))
