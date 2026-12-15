"""Finite-sample audit of the residualized quadratic expansion on H-positive observations."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parents[1]/"experiments"
sys.path.insert(0,str(EXP/"gateP_matched_20261215"))
import evaluate as paired

PIN="f6021a2885b5cf04ddfc54bdb70874985ca9da2c23cb0131f42fd837110d08be"
MODES=("history","linear","ridge","minimum")
SETTINGS=("code","full")
PATHS=("original","batch8","fp32")


def check(condition,message):
    if not condition:
        raise ValueError(message)


def ids(rows,mask):
    return [[r["uid"],r["condition"]] for r,k in zip(rows,mask) if k]


def class_denoms(uid,mask):
    """Integer reciprocals of within-class weights at source and observation levels."""
    values=uid[mask]
    counts={v:np.count_nonzero(values==v) for v in set(values)}
    check(counts,"Empty cell")
    return np.array([len(counts)*counts[i] for i in values],dtype=int)


def balance(uid,fake,mask):
    weights=np.zeros(len(mask))
    for flag in (True,False):
        selected=mask&(fake==flag)
        weights[selected]=.5/class_denoms(uid,selected)
    check(abs(weights.sum()-1)<1.e-12,"Weights")
    return weights


def inputs():
    check(sha256((HERE/"quadratic_protocol.md").read_bytes()).hexdigest()==PIN,"Plan hash")
    rows=[r for r in paired.collect() if r["H"]]
    data=paired.read(paired.I,"measurements")["rows"]+paired.read(paired.J,"blind_all")["rows"]
    base={r["png"]:r for r in data if r.get("gate_h",False)}
    for r in rows:
        o=base.pop(r["png"])
        check(all(r[k]["H"] for k in PATHS),"Eligibility")
        r["old"]=[o[k] for k in ("early","amplitude","late","semantic")]
        r["block"]=o.get("block")
    uid=np.array([r["uid"] for r in rows])
    group=np.array([r["panel"] for r in rows])
    fake=np.array(["reprompt" in r["condition"] for r in rows])
    panels={"dev":group=="dev","test":group=="test","transfer":group=="transfer","both":group!="dev"}
    check(not base and len(rows)==75 and {r["block"] for r,d in zip(rows,panels["dev"]&fake) if d}=={1},
          "Conditional training population")
    for k,n,f in [("dev",23,2),("test",28,1),("transfer",19,2),("both",47,3)]:
        check(np.sum(fake&panels[k])==f and np.sum(~fake&panels[k])==n,"Panel "+k)
    check(not set(uid[panels["dev"]])&set(uid[panels["both"]]),"Leaked source")
    return rows,uid,panels,fake


def normalize(x,w):
    # Inputs have shape (readout, observation, dimension).
    mu=np.einsum("bnd,n->bd",x,w)
    a=x-mu[:,None,:]
    sd=np.sqrt(np.einsum("bnd,n->bd",a*a,w))
    check(np.all(sd>1.e-11),"Near-constant column")
    return a/sd[:,None,:]


def quadratic(x):
    i,j=np.triu_indices(x.shape[-1])
    return x[:,:,i]*x[:,:,j]*np.where(i==j,1.,np.sqrt(2.))


def design(rows,uid,panels,fake,frame,key):
    dev=panels["dev"]
    w=balance(uid,fake,dev)*(~fake)*2
    x=np.array([[r[frame][key],*r[frame][key+"_random"]] for r in rows],float).transpose(1,0,2)
    check(x.shape==(513,75,8),"Design size")
    z=normalize(x,w)
    base=normalize(np.array([r["old"] for r in rows])[None,:,:],w)
    old=np.concatenate((np.ones((1,len(rows),1)),base),axis=2)
    return np.concatenate((np.broadcast_to(old,(*z.shape[:2],5)),z),axis=2)


def fit(W,phi,y,train,w,d0=5):
    """Exact weighted projection of the quadratic features followed by an SVD in the residual space."""
    b,n,d=W.shape
    nt=np.count_nonzero(train)
    check(d<nt and phi.shape[:2]==(b,n) and len(y)==len(w)==n,"Training shape")
    root=np.sqrt(w[train])[None,:,None]
    rhs=phi[:,train,:]*root
    tr=np.asarray(y[train],float)[None,:,None]*root
    wt=W[:,train,:]*root
    q,r=np.linalg.qr(wt,mode="complete")
    check(np.min(abs(np.diagonal(r[:,:d],axis1=1,axis2=2)))>1.e-10,"Linear rank")
    out={}
    for name,k in (("history",d0),("linear",d)):
        block=q[:,:,:k].transpose(0,2,1)
        c=np.linalg.solve(r[:,:k,:k],block@tr)
        out[name]=(W[:,:,:k]@c)[:,:,0]
    # The complement has nt-d rows. Its nonzero singular values are the same
    # as those of the weighted residual matrix without numerical null directions.
    res=phi-W@np.linalg.solve(r[:,:d],block@rhs)
    compl=q[:,:,d:].transpose(0,2,1)
    V=compl@rhs
    target=compl@tr
    u,s,rt=np.linalg.svd(V,full_matrices=False)
    check(np.min(s[:,-1]/s[:,0])>1.e-9,"Residual rank")
    check(np.max(np.abs(wt.transpose(0,2,1)@(res[:,train,:]*root)))<1.e-8,"Orthogonality")
    lam=np.mean(s**2,axis=1)
    coef={}
    for name,l in (("minimum",np.zeros(b)),("ridge",lam)):
        k=s/(s**2+l[:,None])
        a=rt.transpose(0,2,1)@(k[:,:,None]*(u.transpose(0,2,1)@target))
        coef[name]=a[:,:,0]
        out[name]=out["linear"]+(res@a)[:,:,0]
    err=np.max(np.abs(out["minimum"][:,train]-y[train]),axis=1)
    interp=nt-d<=phi.shape[2]
    if interp:
        check(np.max(err)<1.e-8,"Failed interpolation")
        out["minimum"][:,train]=y[train]
    loss={k:np.sum((v[:,train]-y[train])**2*w[train],axis=1) for k,v in out.items()}
    check(np.all(loss["minimum"]<=loss["ridge"]+1.e-9) and
          np.all(loss["ridge"]<=loss["linear"]+1.e-9),"Training risk")
    check(np.allclose(loss["linear"]-loss["minimum"],np.sum((u.transpose(0,2,1)@target)**2,axis=(1,2)),
                      rtol=1.e-9,atol=1.e-11),"Squared gain decomposition")
    diag=dict(linear_rank=d,quadratic_rank=s.shape[1],quadratic_nullity=phi.shape[2]-s.shape[1],
              ridge_scale=float(lam[0]),condition=float(s[0,0]/s[0,-1]),
              max_training_error=float(err[0]),linear_risk=float(loss["linear"][0]),
              training_gain=float((loss["linear"]-loss["minimum"])[0]),
              matched_interpolators=int(np.count_nonzero(err[1:]<1.e-8)),
              max_random_training_error=float(np.max(err[1:])) if b>1 else None)
    return out,loss,diag,coef,res

def stats(rows,uid,panels,fake,out,loss,mode,npath):
    b=out[mode].shape[0]
    dev=panels["dev"]
    scores={k:value.reshape(b,npath,len(rows)) for k,value in out.items()}
    v=scores[mode]
    cut=v[:,:,dev&~fake].max(axis=(1,2))
    low=v.min(axis=1)
    high=v.max(axis=1)
    normal_fail=high>cut[:,None]
    survivor=low<=cut[:,None]
    records={}
    for name in ("test","transfer","both"):
        mask=panels[name]
        ok=mask&~fake
        bad=mask&fake
        w=balance(uid,fake,mask)
        reject=(normal_fail&ok).sum(1)
        left=(survivor&bad).sum(1)
        worst_missed=low[:,bad].min(axis=1)
        visible=(high[:,ok]>=worst_missed[:,None]).sum(1)
        joint=(reject==0)&(left==0)
        def risk(key,clip):
            p=scores[key][:,:,mask]
            if clip:
                p=np.clip(p,0,1)
            return np.mean((p-fake[mask].astype(float))**2,axis=1)@w[mask]
        value=risk(mode,False)
        clip=risk(mode,True)
        baseline=risk("linear",False)
        delta=baseline-value
        improvement=risk("linear",True)-clip
        records[name]=dict(lost=int(reject[0]),miss=int(left[0]),
            lost_ids=ids(rows,ok&normal_fail[0]),miss_ids=ids(rows,bad&survivor[0]),
            free_min_loss=int(visible[0]),normal_max=float(high[0,ok].max()),
            fake_min=float(worst_missed[0]),risk=float(value[0]),clip=float(clip[0]),
            gain=float(delta[0]),clip_gain=float(improvement[0]),
            random_both=int(joint[1:].sum()),random_keep=int((reject[1:]==0).sum()),
            random_free=int((visible[1:]==0).sum()),random_miss_hist=np.bincount(left[1:]).tolist(),
            random_gain_at_least=int((delta[1:]>=delta[0]).sum()),
            random_positive_gain=int((delta[1:]>0).sum()),
            random_clip_gain_at_least=int((improvement[1:]>=improvement[0]).sum()),
            random_delta_median=float(np.median(delta[1:])),random_clip_median=float(np.median(clip[1:])))
    return dict(cut=float(cut[0]),train=float(loss[mode][0]),**records)


def run_set(rows,uid,panels,fake,W,npath):
    m=np.tile(panels["dev"],npath)
    y=np.tile(fake.astype(float),npath)
    weights=np.tile(balance(uid,fake,panels["dev"]),npath)/npath
    out,loss,diag,coef,res=fit(W,quadratic(W[:,:,5:]),y,m,weights)
    details={k:stats(rows,uid,panels,fake,out,loss,k,npath) for k in MODES}
    per_image=[]
    for i,r in enumerate(rows):
        t=dict(uid=r["uid"],condition=r["condition"],panel=r["panel"])
        for k in MODES:
            t[k]=out[k][0,i::len(rows)].tolist()
        per_image.append(t)
    return dict(fit=diag,scores=details,rows=per_image)


def compute(source=None):
    data=inputs() if source is None else source
    summary={}
    for key in SETTINGS:
        a={}
        all_paths=[]
        for frame in PATHS:
            W=design(*data,frame,key)
            a[frame]=run_set(*data,W,1)
            all_paths.append(W)
        a["joint"]=run_set(*data,np.concatenate(all_paths,axis=1),3)
        summary[key]=a
    return dict(protocol=PIN,results=summary)


if __name__=="__main__":
    summary=compute()
    path=HERE/"quadratic.json"
    with path.open("x",encoding="utf8") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    for key,parts in summary["results"].items():
        for frame,x in parts.items():
            print(key,frame,x["fit"])
            for k,d in x["scores"].items():
                print(k,"train",round(d["train"],6),"test and transfer",
                      [(round(z["risk"],4),round(z["clip"],4),z["lost"],z["miss"],z["free_min_loss"],z["random_both"])
                       for z in (d["test"],d["transfer"],d["both"])])
