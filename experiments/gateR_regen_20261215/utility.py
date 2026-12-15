"""Replay fixed window rules, then bound what labels could achieve in the same window."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import numpy as np
import json,sys

HERE=Path(__file__).resolve().parent
M=HERE.parent/"gateM_slots_20261214"
H=HERE.parent/"gateH_late_20261214"
G=HERE.parent/"gateG_transfer_20261212"
sys.path.insert(0,str(M))
import moments,robustness
from analysis import ensure,verified
from hashlib import sha256

PIN="2fbe2f9ee2136935e55faa04c73d1197b175565004d5d3c731824f3cd6fa229e"
HIST="49e7b9ebba10682e416b600098e71e82325c3d74e30082722b0ca1d19ebc8ec4"


def load(p,name):
    return json.loads((p/(name+".json")).read_bytes())


def inputs():
    for name,h in verified(HERE/"plan.json",PIN).items():
        ensure(sha256((HERE/name).read_bytes()).hexdigest()==h,"Pinned file")
    new=load(HERE,"regen")
    ensure(new["plan"]==PIN and len(new["rows"])==17,"Plan")
    dev=verified(M/"dev.json",robustness.D_HASH)["rows"]
    old=verified(M/"test.json",robustness.T_HASH)["rows"]
    guard=verified(M/"guard.json",robustness.G_HASH)["rows"]
    previous=load(H,"results")
    ensure(previous["inputs"]["amplitude_archive"]==HIST,"Archived data")
    history=[dict(uid=r["uid"],condition=r["condition"],early=r["early_margin"],
                  amplitude=r["path_margin"],late=r["late_score"],H=r["combined"],panel="history")
             for r in previous["records"] if r["panel"] in ("panel_dct","paired_dct","failures_dct") and
             r["base"] and "imprint" not in r["condition"]]
    originals={}
    for r in verified(G/"amplitude_archive.json",HIST)["rows"]:
        if r["arm"]=="dct" and r["base"] and "imprint" not in r["condition"]:
            ensure(r["before"] and not r["flag"],"Original")
            key=(r["uid"],r["condition"])
            ensure(originals.setdefault(key,r)["rgb"]==r["rgb"],"Pixels")
    prior={s["rgb"]:s for s in old}
    by_id={(r["uid"],r["condition"]):r for r in new["rows"]}
    ensure(len(originals)==len(history)==108 and len(guard)==24 and len(dev)==22,"Counts")
    overlap=0
    for row in history:
        k=row["uid"],row["condition"]
        r=originals.pop(k)
        ensure(abs(row["amplitude"]-r["margins"]["path"])<1e-8,"Amplitude")
        row["rgb"]=r["rgb"]
        if 0<=row["amplitude"]<=.003 or k[1]=="regen_s06":
            measured=by_id.pop(k)
            ensure(measured["rgb"]==r["rgb"] and measured["bs"]==8 and measured["H"]==row["H"]
                   and measured["delta"]<1e-6 and measured["q"]==2041,"DCT readout")
            ensure(all(abs(measured[f]-row[f])<1e-8 for f in ("early","amplitude","late")),"Scores")
            if r["rgb"] in prior:
                ref=prior[r["rgb"]]
                ensure(np.allclose(measured["x"],ref["x"],rtol=0,atol=1e-9) and
                       np.allclose(measured["random"],ref["random"],rtol=0,atol=1e-8),"Feature overlap")
                overlap+=1
            row.update(measured)
    ensure(not originals and not by_id,"Missing")
    rows=dev+history+guard
    ensure(len({r["rgb"] for r in rows})==len(rows),"Overlap across groups")
    return rows,dict(replayed=len(new["rows"]),overlap=overlap,source_count=len({r["uid"] for r in new["rows"]}),
              same_tuple=sum(r["same"] for r in new["rows"]),worst_old_score=max(t["delta"] for t in new["rows"]),
              worst_reembedding=max(t["split_error"] for t in new["rows"]))


def interval(good,bad):
    # Weight w on L and 1-w on the quadratic. Each negative must strictly outrank each positive.
    low,high=F(0),F(1)
    for y in bad:
        for x in good:
            a=y[0]-x[0]
            b=y[1]-x[1]
            if a==b and b<=0:
                return None
            if a>b:
                low=max(low,-b/(a-b))
            if a<b:
                high=min(high,b/(b-a))
            if low>=high:
                return None
    w=(low+high)/2
    valid=lambda z:w*z[0]+(1-w)*z[1]
    ensure(min(map(valid,bad))>max(map(valid,good)),"Strict separation")
    return dict(lo=str(low),hi=str(high),mid=str(w),low_valid=bool(low==0 and
          min(z[1] for z in bad)>max(z[1] for z in good)),high_valid=bool(high==1 and
          min(z[0] for z in bad)>max(z[0] for z in good)))


def search(values,normal,attack):
    good=[p for p,n in zip(values,normal) if n]
    bad=[p for p,f in zip(values,attack) if f]
    ensure(len(bad)==2 and good,"Window")
    mono=[sum(x[0]>=y[0] and x[1]>=y[1] for x in good) for y in bad]
    records=[interval(good,[y]) for y in bad]
    both=interval(good,bad)
    return dict(dominated=mono,single=records,both=both,monotone_missed=sum(t>0 for t in mono),
                linear_missed=0 if both else 1 if any(records) else 2)

def evaluate():
    rows,audit=inputs()
    num=len(rows)
    group=np.array([r["panel"] for r in rows])
    dev=group=="dev";test=~dev
    attack=np.array(["reprompt" in r["condition"] for r in rows])
    regen=np.array([r["condition"]=="regen_s06" for r in rows])
    normal=test&~regen&~attack
    early=np.array([r["early"] for r in rows])
    amp=np.array([r["amplitude"] for r in rows])
    late=np.array([r["late"] for r in rows])
    allowed=(early>=0)&(amp>=0)
    active=allowed&(amp<=.003)
    ensure((normal.sum(),regen.sum(),attack.sum(),(active&test&attack).sum())==(119,5,8,2),"Counts")
    ensure(all(not active[i] or "x" in r for i,r in enumerate(rows)),"Readout missing")
    uid=np.array([r["uid"] for r in rows])
    measured=np.array(["x" in r for r in rows])
    w=moments.a.weights(uid,dev)
    x=np.zeros((num,513,4))
    x[measured]=np.array([[r["x"],*r["random"]] for r in rows if "x" in r])
    quad=moments.moments(x,w,2041)["quadratic"]
    qcut=quad[dev].max(0)
    ensure(abs(qcut[0]-load(M,"results")["dct"]["results"]["quadratic"]["cut"])<1e-9,"Same fitting")
    def z(v):
        mu=w@v
        sd=np.sqrt(w@((v-mu)**2))
        ensure(np.all(sd>1e-8),"Scale")
        return (v-mu)/sd
    blend=z(quad)+z(late)[:,None]
    cut=blend[dev].max(0)
    L=late[:,None]>.06
    B=quad>qcut
    strategies=dict(base=np.ones_like(quad,dtype=bool),early_amplitude=np.broadcast_to(allowed[:,None],quad.shape))
    for name,v in (("H",np.broadcast_to(L,quad.shape)),("sum",blend>cut),
                   ("quadratic",B),("either",L|B),("both",L&B)):
        strategies[name]=allowed[:,None]&~(active[:,None]&v)
    ensure(np.all(strategies["H"][:,0]==np.array([r["H"] for r in rows])),"Gate H")
    def labels(mask):
        return [[s["uid"],s["condition"]] for s,m in zip(rows,mask) if m]
    def stats(v):
        losses=(~v[normal]).sum(0);legal=(~v[regen]).sum(0);left=v[attack].sum(0)
        return dict(lost=int(losses[0]),legal_lost=int(legal[0]),survive=int(left[0]),
          normal_ids=labels(normal&~v[:,0]),regen_ids=labels(regen&~v[:,0]),miss_ids=labels(attack&v[:,0]),
          random_joint=int(((losses[1:]==0)&(legal[1:]==0)&(left[1:]==0)).sum()),
          random_all_utility=int(((losses[1:]==0)&(legal[1:]==0)).sum()),
          random_histogram=np.bincount(left[1:]).tolist())
    actual={k:stats(v) for k,v in strategies.items()}
    pick=active&test
    good=(normal|regen)[pick]
    f=attack[pick]
    def solve(i,decimal=False):
        to_rat=(lambda a:F(str(float(a)))) if decimal else (lambda a:F(float(a)))
        arr=[(to_rat(a),to_rat(b)) for a,b in zip(late[pick],quad[pick,i])]
        return search(arr,good,f)
    sol=solve(0)
    rep=solve(0,True)
    ensure((sol["monotone_missed"],sol["linear_missed"])==(rep["monotone_missed"],rep["linear_missed"]),"Exact")
    refs=[solve(i) for i in range(1,513)]
    frontier=dict(actual=sol,actual_decimal=rep,targets=labels(attack&pick),good=labels((regen|normal)&pick),
         random_linear=np.bincount([t["linear_missed"] for t in refs],minlength=3).tolist(),
         random_monotone=np.bincount([t["monotone_missed"] for t in refs],minlength=3).tolist())
    table=[]
    for i,r in enumerate(rows):
        item={k:r[k] for k in ("panel","uid","condition","rgb","early","amplitude","late","H")}
        item["window"]=bool(active[i])
        if measured[i]:
            item.update(quadratic=float(quad[i,0]),sum_z=float(blend[i,0]))
        item["pred"]={k:bool(v[i,0]) for k,v in strategies.items()}
        table.append(item)
    return dict(audit=audit,dev_in_window=int((dev&active).sum()),active_normals=int((normal&active).sum()),
                active_legal=int((regen&active).sum()),qc=float(qcut[0]),cut=float(cut[0]),
                fixed=actual,frontier=frontier,rows=table)


if __name__=="__main__":
    out=evaluate()
    with (HERE/"results.json").open("x",encoding="utf8") as file:
        json.dump(out,file,allow_nan=False,indent=2)
        file.write("\n")
    print(out["audit"])
    for k,v in out["fixed"].items():
        print(k,v["lost"],v["legal_lost"],v["survive"],v["random_joint"])
    print(out["frontier"]["actual"],out["frontier"]["random_linear"],out["frontier"]["random_monotone"])
