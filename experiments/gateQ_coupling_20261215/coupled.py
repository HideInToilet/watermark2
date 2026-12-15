"""Offline paired estimates, exact alignment diagnostics, and fixed ridge scores."""
from pathlib import Path
from hashlib import sha256
from math import log,lgamma,exp
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE.parent/"gateP_matched_20261215"
sys.path.insert(0,str(P))
import evaluate as ep

PLAN="871f9e18992fc1544ee9e460742239ed1cdc6831d3b886b5244795ce5e67584c"
KINDS=ep.KINDS
GROUPS=ep.GROUPS
DIM=(4885,4901)
RIDGES={"regularized":2.**-22,"unweighted":0.,"raw":np.inf}


def check(ok,label):
    if not ok:
        raise ValueError(label)


def summary(x):
    a=np.array(x,float)
    if not a.size:
        return None
    return dict(mean=float(a.mean()),median=float(np.median(a)),min=float(a.min()),max=float(a.max()),
                p05=float(np.quantile(a,.05)),p95=float(np.quantile(a,.95)))


def coupling(q,k):
    # Squared projection coefficient of a single normalized coordinate on the raw Gaussian.
    return exp(log(2./q)+2.*(lgamma((q-k+1)/2.)-lgamma((q-k)/2.)))


def inputs():
    plan=ep.verified(HERE/"plan.json",PLAN)
    for f,h in plan.items():
        check(sha256((HERE/f).read_bytes()).hexdigest()==h,"Plan "+f)
    old=ep.collect()
    docs={}
    records=[]
    mapping=[]
    for group in GROUPS:
        prior=[r for r in old if r["panel"]==group]
        doc=ep.read(HERE,group)
        check(doc["plan"]==PLAN and doc["group"]==group and
              doc["prior"]==sha256((P/(group+".json")).read_bytes()).hexdigest(),"Inputs")
        size=len(prior)
        check(len(doc["rows"])==size,"Rows")
        check([(p["i"],p["j"]) for p in doc["pairs"]]==[(i,j) for i in range(size) for j in range(i)],"Pairing")
        base=len(records)
        for i,(r,s) in enumerate(zip(prior,doc["rows"],strict=True)):
            check((r["uid"],r["condition"],r["png"],r["H"])==(s["uid"],s["condition"],s["png"],s["H"])
                and s["same"] and len(s["score_delta"])==3 and max(s["score_delta"])<1e-6,"Observation")
            check(tuple(b["q"] for b in s["bands"])==DIM,"Dimensions")
            records.append(s)
        for pair in doc["pairs"]:
            i,j=base+pair["i"],base+pair["j"]
            same=records[i]["uid"]==records[j]["uid"]
            check(same==("D" in pair),"Source")
            check(np.max(np.abs(pair["R"]+pair["C"]))<=1.+1.e-10,"Cosine")
            if same:
                check(np.max(np.abs(np.array(pair["C"])-1))<1.e-10,"Same blind code")
            mapping.append((group,i,j,pair))
        docs[group]=sha256((HERE/(group+".json")).read_bytes()).hexdigest()
    check(len(records)==len(old)==79 and len(mapping)==1013,"Coverage")
    def array(key):
        return np.asarray([[b[key] for b in s["bands"]] for s in records])
    t=array("T")
    refs=array("reference")
    crosses=array("cross").transpose(0,2,3,1,4).reshape(len(old),3,3,8)
    angles=array("angles")
    check(t.shape==(79,2,3,4,4) and angles.shape==(79,2,3,3,4) and refs.shape==(79,2,3,3),"Arrays")
    check(all(np.isfinite(v).all() for v in (t,refs,crosses,angles)),"Finite")
    check(np.max(np.abs(np.tril(t,-1)))<1.e-10,"Triangular")
    check(np.max(np.abs(np.diagonal(refs,axis1=-2,axis2=-1)-1))<1.e-12 and
          np.linalg.eigvalsh(refs).min()>-1.e-12,"Gram")
    errors=[]
    for i,name in enumerate(KINDS):
        prior=np.array([r[name]["code"] for r in old])
        err=np.max(np.abs(crosses[:,i,i]-prior))
        errors.append(float(err))
        check(err<1.e-7,"Gate P match")
        lengths=np.array([r[name]["code_lengths"] for r in old])
        check(np.max(np.abs(np.diagonal(t[:,:,i],axis1=-2,axis2=-1).reshape(79,8)-lengths))<1e-9,"Lengths")
        if i:
            check(np.max(np.abs(angles[:,:,0,i]-np.array([r[name]["angles"] for r in old])))<1.e-8,"Angles")
    return old,mapping,t,refs,crosses,angles,dict(digests=docs,delta=errors,
                    max_score_error=float(np.max([r["score_delta"] for r in records])))


class Study:
    def __init__(self,rows):
        self.rows=rows
        self.ids=np.asarray([t["uid"] for t in rows])
        self.group=np.asarray([t["panel"] for t in rows])
        self.dev=self.group=="dev"
        self.fake=np.asarray(["reprompt" in t["condition"] for t in rows])
        self.gate=np.asarray([t["H"] for t in rows])
        self.normal=self.dev&~self.fake
        self.training=self.dev&self.fake
        self.wn=ep.a.weights(self.ids,self.normal)
        self.wf=ep.a.weights(self.ids,self.training)
        self.targets=(~self.dev)&self.fake&self.gate
        check((self.normal.sum(),self.training.sum(),self.targets.sum())==(23,3,3),"Fit")
        self.groups=dict(test=self.group=="test",transfer=self.group=="transfer",both=~self.dev)
        self.baseline=ep.read(P,"results")["paths"]

    def bank(self,kind):
        return np.array([[r[kind]["code"],*r[kind]["code_random"]] for r in self.rows])

    def labels(self,m):
        return [[r["uid"],r["condition"]] for r,k in zip(self.rows,m) if k]

    def outcomes(self,passed):
        if passed.ndim==1:
            passed=passed[:,None]
        final=passed&self.gate[:,None]
        tables={}
        for k,mask in self.groups.items():
            loss=(~final[mask&~self.fake]).sum(0)
            remain=final[mask&self.fake].sum(0)
            stats=dict(loss=int(loss[0]),survive=int(remain[0]),lost=self.labels(mask&~self.fake&~final[:,0]),
                       missed=self.labels(mask&self.fake&final[:,0]))
            if len(loss)>1:
                check(len(loss)==513,"Random dimensions")
                stats.update(random_pass=int(((loss[1:]==0)&(remain[1:]==0)).sum()),
                         random_no_loss=int((loss[1:]==0).sum()),random_remaining=np.bincount(remain[1:]).tolist())
            tables[k]=stats
        return tables

    def conditioned(self,kind):
        x=self.bank(kind)
        ranks=np.searchsorted(np.unique(self.ids),self.ids)
        shifted=x[np.arange(79)[:,None],1+(ranks[:,None]+np.arange(512)[None,:])%512]
        check(np.array_equal(np.sort(shifted,axis=1),np.sort(x[:,1:],axis=1)),"Marginal")
        bank=np.concatenate((x[:,:1],shifted),axis=1)
        v=ep.a.score(bank,self.ids,self.normal,self.training)["perpendicular"]
        cut=v[self.normal].min(0)
        table=self.outcomes(v>=cut)
        baseline=self.baseline[kind]["methods"]["V4"]
        for k in table:
            check(table[k]["loss"]==baseline[k]["loss"] and table[k]["survive"]==baseline[k]["survive"],"Axis check")
        return table

    def pairs(self,pairs):
        x=self.bank("original")
        first=0
        groups={}
        for panel,i,j,pair in pairs:
            same=self.ids[i]==self.ids[j]
            flag=("same_"+("normal","mixed","forged")[int(self.fake[i])+int(self.fake[j])]) if same else "other"
            bank=x[i,1:]*x[j,1:]
            cos=lambda a,b:float(np.vdot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
            targets=np.repeat(np.array(pair["R"]),4)
            prod=bank.mean(0)
            stats=dict(template=np.mean(pair["C"]),residual=np.mean(pair["R"]),estimate=np.mean(prod),
                       absolute_coordinate_error=np.abs(prod-targets).mean(),
                       absolute_error=abs(np.mean(prod-targets)),bias=np.mean(prod-targets),
                       first_256=np.mean(bank[:256]),last_256=np.mean(bank[256:]),
                       normalized_random=cos(x[i,1:],x[j,1:]),real_cosine=cos(x[i,0],x[j,0]))
            if same:
                stats.update(direction=np.mean(pair["D"]))
            for name in (panel,"all"):
                groups.setdefault(name,{}).setdefault(flag,[]).append((i,j,stats))
            first+=1
        result={}
        for name,table in groups.items():
            result[name]={}
            for flag,rows in table.items():
                a=np.array([s["residual"] for _,_,s in rows])
                b=np.array([s["estimate"] for _,_,s in rows])
                summary_stats={k:summary([s[k] for _,_,s in rows]) for k in rows[0][2]}
                sources={int(self.ids[i]) for i,j,_ in rows}|{int(self.ids[j]) for i,j,_ in rows}
                result[name][flag]=dict(count=len(rows),sources=len(sources),stats=summary_stats,
                                         rmse=float(np.sqrt(np.mean((a-b)**2))))
        check(first==1013 and result["transfer"]["same_normal"]["count"]==23,"Pair count")
        return result

    def fit(self,x):
        mu=self.wn@x
        sd=np.sqrt(self.wn@(x-mu)**2)
        check(sd.min()>1.e-8,"SD")
        z=(x-mu)/sd
        axis=self.wf@z
        check(np.linalg.norm(axis)>1.e-9,"Training")
        return mu,sd,axis/np.linalg.norm(axis)

    def vscore(self,x,fit=None):
        mu,sd,u=self.fit(x) if fit is None else fit
        z=(x-mu)/sd
        return np.maximum(0.,(z*z).sum(1)-(z@u)**2)

    def swap(self,cross,refs,angles):
        base=cross[:,0,0]
        fit=self.fit(base)
        v0=self.vscore(base,fit)
        cut0=v0[self.normal].min()
        check(abs(cut0-1.7406067559498763)<1.e-8,"Cut")
        out={}
        for i,kind in enumerate(KINDS[1:],1):
            other=self.bank(kind)[:,1:]
            raw=self.bank("original")[:,1:]
            # The pairing uses the same random direction for both arithmetic paths.
            estimate=np.mean((raw-other)**2,axis=(1,2))
            truth=2*(1-refs[:,:,0,i]).mean(1)
            result=dict(reference_cos=summary(refs[:,:,0,i].mean(1)),direction_cos=summary(angles[:,:,0,i].mean((1,2))),
                reference_dist2=summary(truth),paired_bank_dist2=summary(estimate),
                bank_dist2_error=summary(estimate-truth),vector=attribution(cross,i))
            for joint in (False,True):
                fields={}
                scores=np.zeros(cross.shape[:3])
                for a,b in ((0,0),(i,0),(0,i),(i,i)):
                    v=self.vscore(cross[:,a,b],None if joint else fit)
                    cut=v[self.normal].min() if joint else cut0
                    scores[:,a,b]=v
                    if joint and a==i and b==i:
                        check(abs(cut-self.baseline[kind]["methods"]["V4"]["cut"])<1.e-6,"Prior fit")
                    label=("new" if a else "old")+"_direction_"+("new" if b else "old")+"_reference"
                    fields[label]=dict(cut=float(cut),target=v[self.targets].tolist(),outcomes=self.outcomes(v>=cut))
                fields["score_change"]=attribution(scores,i)
                result["refit" if joint else "fixed"]=fields
            out[kind]=result
        return out

    def ridge(self,t):
        output={}
        original={}
        for i,kind in enumerate(KINDS):
            x=self.bank(kind).reshape(79,513,2,4)
            s2=np.linalg.svd(t[:,:,i],compute_uv=False)**2
            table=dict(smallest_sigma=summary(np.sqrt(s2[:,:,-1])),methods={})
            for name,lam in RIDGES.items():
                weight,tr=shrink(t[:,:,i],lam)
                check(np.allclose(np.trace(weight,axis1=-2,axis2=-1),1.,rtol=0,atol=1.e-12),"Unit trace")
                scores=np.einsum("irbk,ibkl,irbl->irb",x,weight,x).mean(axis=2)
                if lam==0.:
                    check(np.allclose(scores,(x*x).mean((2,3)),atol=1.e-12,rtol=0),"Flat spectrum")
                if i==0:
                    original[name]=scores
                delta=np.abs(scores-original[name])
                item=dict(trace=summary(tr),raw_mean=float(scores[:,1:].mean()),paired_abs_change=summary(delta[:,0]),
                          paired_random_change=summary(delta[:,1:]),targets=scores[self.targets,0].tolist(),
                          real=scores[:,0].tolist(),random_mean_by_query=np.mean(scores[:,1:],axis=1).tolist())
                for low in (True,False):
                    cut=scores[self.normal].min(0) if low else scores[self.normal].max(0)
                    passed=(scores>=cut if low else scores<=cut)
                    item["low" if low else "high"]=dict(cut=float(cut[0]),outcomes=self.outcomes(passed))
                table["methods"][name]=item
            output[kind]=table
        return output


def shrink(t,lam):
    u,s,_=np.linalg.svd(t,full_matrices=False)
    if np.isinf(lam):
        w=s*s
    elif lam==0.:
        check(np.all(s>1e-12),"Rank at zero")
        w=np.ones_like(s)
    else:
        w=s*s/(s*s+lam)
    tr=w.sum(-1)
    check(np.min(tr)>1.e-14,"Degenerate shrinkage")
    return (u*(w/tr[...,None])[...,None,:])@np.swapaxes(u,-1,-2),tr


def attribution(x,i):
    d=x[:,i,0]-x[:,0,0]
    r=x[:,0,i]-x[:,0,0]
    delta=x[:,i,i]-x[:,0,0]
    inter=delta-d-r
    total=np.mean(delta**2)
    check(total>0,"Attribution requires a change")
    shares=[np.mean((z+inter/2)*delta)/total for z in (d,r)]
    check(abs(sum(shares)-1.)<1e-10,"Additivity")
    return dict(direction_mse=float(np.mean(d**2)),reference_mse=float(np.mean(r**2)),
            interaction_mse=float(np.mean(inter**2)),total_mse=float(total),
            symmetric_direction=float(shares[0]),symmetric_reference=float(shares[1]))


def compute():
    old,mapping,t,refs,cross,angles,audit=inputs()
    study=Study(old)
    return dict(audit=audit,targets=study.labels(study.targets),
        coupling={str(q):[coupling(q,k) for k in range(4)] for q in DIM},
        pairs=study.pairs(mapping),source_shift={kind:study.conditioned(kind) for kind in KINDS},
        path=study.swap(cross,refs,angles),ridge=study.ridge(t))


if __name__=="__main__":
    out=compute()
    with (HERE/"results.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print(out["audit"])
    for p,table in out["ridge"].items():
        for k,t in table["methods"].items():
            a=t["low"]["outcomes"]["both"]
            b=t["high"]["outcomes"]["both"]
            print(p,k,[a["loss"],a["survive"],a["random_pass"]],[b["loss"],b["survive"],b["random_pass"]])
    print("Pair count",sum(v["count"] for v in out["pairs"]["all"].values()))
