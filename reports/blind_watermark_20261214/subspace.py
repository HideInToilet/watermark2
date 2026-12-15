"""Subspace dimension and matched controls for a fixed collection of blind projections."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE.parents[1]/"experiments"/"gateP_matched_20261215"
sys.path.insert(0,str(P))
import evaluate as matched

def require(ok,message):
    if not ok:
        raise ValueError(message)


def controls(rows,kind):
    n=len(rows)
    actual=np.array([r[kind]["code"] for r in rows]).reshape(n,1,8)
    common=np.array([r[kind]["code_random"] for r in rows])
    require(common.shape==(n,512,8) and 1<=n<=512,"Control bank shape")
    ranks=np.argsort(np.argsort([r["png"] for r in rows]))
    indices=(ranks[:,None]+np.arange(512)[None,:])%512
    shifted=common[np.arange(n)[:,None],indices]
    require(np.array_equal(np.sort(common,axis=1),np.sort(shifted,axis=1)),"Marginal change")
    rotated=np.empty_like(common)
    for j in range(2):
        rng=np.random.Generator(np.random.PCG64(202612150+j))
        w=rng.standard_normal((n,512,4))
        loc=slice(4*j,4*(j+1))
        norms=np.linalg.norm(actual[:,:,loc],axis=-1,keepdims=True)
        rotated[:,:,loc]=w/np.linalg.norm(w,axis=-1,keepdims=True)*norms
        require(np.max(np.abs(np.linalg.norm(rotated[:,:,loc],axis=-1)-norms[:,:,0]))<1.e-12,"Band norm")
    return np.concatenate((actual,common,shifted,rotated),axis=1)


BANKS={"fixed":slice(1,513),"distinct":slice(513,1025),"within":slice(1025,1537)}


def solve(z,train_fake):
    # All three fake development observations have different source ids.
    y=z[train_fake].transpose(1,0,2)
    require(y.shape[1:]==(3,8),"Development directions")
    _,s,vt=np.linalg.svd(y,full_matrices=False)
    require(np.all(s[:,-1]>1.e-9) and np.all(np.diff(s,axis=1)<-1.e-9),"Singular vectors")
    mu=y.mean(axis=1)
    mean=mu/np.linalg.norm(mu,axis=1,keepdims=True)
    total=(z*z).sum(axis=-1)
    out={"mean":np.maximum(0.,total-np.einsum("ijk,jk->ij",z,mean)**2)}
    squares=np.einsum("ijk,jrk->ijr",z,vt)**2
    cum=np.cumsum(squares,axis=-1)
    for rank in range(1,4):
        out["rank"+str(rank)]=np.maximum(0.,total-cum[:,:,rank-1])
    return out,s[0]


def summary(a):
    return dict(median=float(np.median(a)),p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))


def pair_test(z,uid,fake,gate,where):
    target=where&fake&gate
    n=where&~fake&gate
    require(target.sum()==2 and np.all(uid[target]==261596) and n.sum()==19,"Pair")
    y,x=z[target]
    A,B,C=(y*y).sum(1),(x*x).sum(1),(y*x).sum(1)
    lower=(A*B-C*C)/(A+B+2*np.abs(C))
    w=y+np.where(C[:,None]>=0,1.,-1.)*x
    v=(z*z).sum(2)-(z*w[None,:,:]).sum(2)**2/(w*w).sum(1)
    require(np.max(np.abs(v[target]-lower))<1e-9,"Pair minimax")
    normal_loss=(v[n]<=lower).sum(0)
    forced=(((z[n]*z[n]).sum(2))<=lower).sum(0)
    require(np.all(normal_loss>=forced),"Necessity")
    require(min(np.min(np.abs(v[n]-lower)),np.min(np.abs((z[n]*z[n]).sum(2)-lower)))>1.e-10,"Near tie")
    cosine=C/np.sqrt(A*B)
    pairs=[(i,j) for i in np.flatnonzero(n) for j in np.flatnonzero(n) if i<j and uid[i]==uid[j]]
    def cos(i,j):
        return (z[i]*z[j]).sum(1)/np.sqrt((z[i]**2).sum(1)*(z[j]**2).sum(1))
    benign=np.median([cos(i,j) for i,j in pairs],axis=0)
    return dict(real=dict(cos=float(cosine[0]),normal_pair_median=float(benign[0]),normal_pairs=len(pairs),
                          lower=float(lower[0]),forced=int(forced[0]),label_aware_loss=int(normal_loss[0])),
                controls={k:dict(cos=summary(cosine[s]),abs_cos=summary(np.abs(cosine[s])),
                                 normal_pair_median=summary(benign[s]),lower=summary(lower[s]),
                                 impossible_by_pair=int((forced[s]>0).sum()),
                                 label_aware_success=int((normal_loss[s]==0).sum())) for k,s in BANKS.items()})

def compute(rows=None):
    if rows is None:
        rows=matched.collect()
    uid=np.array([r["uid"] for r in rows])
    group=np.array([r["panel"] for r in rows])
    dev=group=="dev"
    fake=np.array(["reprompt" in r["condition"] for r in rows])
    normal=dev&~fake
    train_fake=dev&fake
    require(len(np.unique(uid[train_fake]))==3 and normal.sum()==23,"Fitting split")
    wn=matched.a.weights(uid,normal)
    audit=matched.read(P,"results")["paths"]
    result={}
    for kind in matched.KINDS:
        gates=np.array([r[kind]["H"] for r in rows])
        bank=controls(rows,kind)
        mu=np.einsum("i,ijk->jk",wn,bank)
        scale=np.sqrt(np.einsum("i,ijk->jk",wn,(bank-mu)**2))
        require(scale.min()>1.e-8,"Scale")
        z=(bank-mu)/scale
        values,svals=solve(z,train_fake)
        case=dict(singular_values=svals.tolist(),
                  pair=pair_test(z,uid,fake,gates,group=="transfer"),models={})
        for name,v in values.items():
            cut=v[normal].min(axis=0)
            passed=gates[:,None]&(v>=cut)
            record=dict(cut=float(cut[0]))
            for label,g in (("test",group=="test"),("transfer",group=="transfer"),("both",~dev)):
                loss=(~passed[g&~fake]).sum(0)
                remain=passed[g&fake].sum(0)
                controls_stats={k:dict(joint=int(((loss[s]==0)&(remain[s]==0)).sum()),
                                  retain_normal=int((loss[s]==0).sum()),
                                  catch_all=int((remain[s]==0).sum()),
                                  histogram=np.bincount(remain[s],minlength=int(np.sum(g&fake&gates))+1).tolist())
                                  for k,s in BANKS.items()}
                record[label]=dict(loss=int(loss[0]),survive=int(remain[0]),controls=controls_stats,
                    false_rejections=[[r["uid"],r["condition"]] for r,b in zip(rows,g&~fake&~passed[:,0]) if b],
                    missed=[[r["uid"],r["condition"]] for r,b in zip(rows,g&fake&passed[:,0]) if b])
                if name=="mean":
                    prev=audit[kind]["methods"]["V4"]
                    q=prev[label]
                    require(abs(cut[0]-prev["cut"])<1.e-9 and loss[0]==q["loss"] and remain[0]==q["survive"]
                            and controls_stats["fixed"]["joint"]==q["random_success"]
                            and controls_stats["fixed"]["retain_normal"]==q["random_no_loss"]
                            and controls_stats["fixed"]["histogram"]==q["random_survivors"],"Matched controls")
            case["models"][name]=record
        result[kind]=case
    return result


if __name__=="__main__":
    out=compute()
    with (HERE/"subspace.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False,indent=2)
        f.write("\n")
    for k,v in out.items():
        print(k,[(key,t["impossible_by_pair"],t["label_aware_success"]) for key,t in v["pair"]["controls"].items()])
        for method,m in v["models"].items():
            print(method,round(m["cut"],4),[(m[g]["loss"],m[g]["survive"],[z["joint"] for z in m[g]["controls"].values()]) for g in ("test","transfer","both")])
