"""Within-path calibration, matched random frames and changes against the original path."""
from pathlib import Path
from hashlib import sha256
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent
I=ROOT.parent/"gateI_blind_20261214"
J=ROOT.parent/"gateJ_transfer_20261214"
N=ROOT.parent/"gateN_local_20261215"
O=ROOT.parent/"gateO_precision_20261215"
sys.path.insert(0,str(I))
import analysis as a
from analysis import ensure,verified

PLAN="7535d0425c092d91ae4a3933e6ff037aec9f9826af21fc5f0a8dec1ef321fcc2"
GROUPS=("dev","test","transfer")
KINDS=("original","batch8","fp32")


def read(d,name):
    return json.loads((d/(name+".json")).read_bytes())


def collect():
    for k,h in verified(ROOT/"plan.json",PLAN).items():
        ensure(sha256((ROOT/k).read_bytes()).hexdigest()==h,"Plan")
    initial=verified(I/"measurements.json","fea525d5ac88877720afe846259ae14d38e7018444049c3dde555b57706b272b")["rows"]
    control=verified(I/"controls.json","616a9f5479dfc45b8b05875c88ac4369da29587cc81f4b0e991248aa1ff159de")["rows"]
    old=verified(J/"blind_all.json","369bd0b3871a4f567e6e010a0b8a50761844f71426ef5b52b29a2c2afc34671a")
    bank=read(ROOT,"original")
    ensure(bank["worker"]==sha256((ROOT/"original196.py").read_bytes()).hexdigest() and bank["plan"]==PLAN,"Original controls")
    prior={t["png"]:t for t in initial+[r for r in old["rows"] if r["base"]]}
    random={r["png"]:r["random"] for r in control[:56]}
    full={t["png"]:t["full_random"] for t in bank["rows"]}
    earlier={r["png"]:r["variants"] for g in GROUPS[1:] for r in read(O,g)["rows"]}
    spatial={r["png"]:r for r in read(N,"contrast")["native"]["per_image"]}
    ensure(len(prior)==79 and len(random)==56 and len(full)==23 and len(earlier)==8,"Controls")
    rows=[]
    for label,count in zip(GROUPS,(26,30,23),strict=True):
        d=read(ROOT,label)
        ensure(d["plan"]==PLAN and d["group"]==label and len(d["rows"])==count,"Groups")
        for r in d["rows"]:
            p=r["png"]
            s=prior.pop(p)
            ensure((s["uid"],s["condition"],s["gate_h"],r["panel"],r["plan"])==
                   (r["uid"],r["condition"],r["H"],label,PLAN),"Mismatch")
            u=r["original"]
            for k in ("code","full"):
                ensure(np.allclose(u[k],s["features"][k],atol=1e-8,rtol=0),"Inversion")
            u.update(H=s["gate_h"],amplitude=s["amplitude"],base=True,same=True,
                   native=spatial[p]["mean_square"],random_max=spatial[p]["random_max"],
                   full_random=full.pop(p) if label=="transfer" else s["random"],
                   code_random=s["random"] if label=="transfer" else random.pop(p))
            if p in earlier:
                v=earlier.pop(p)
                for name in KINDS:
                    for x in ("full","code"):
                        ensure(np.allclose(r[name][x],v[name][x],atol=1e-6,rtol=0),"Precision")
                    ensure(abs(np.mean(np.square(v[name]["native"]))-r[name]["native"])<1e-6,"Spatial")
            rows.append(r)
    ensure(not prior and not full and not random and not earlier,"Missing observation")
    return rows


def evaluate(rows):
    uid=np.array([r["uid"] for r in rows])
    group=np.array([r["panel"] for r in rows])
    f=np.array(["reprompt" in r["condition"] for r in rows])
    dev=group=="dev"
    check=~dev
    original_gate=np.array([r["H"] for r in rows])
    ref=np.array([r["original"]["native"] for r in rows])
    output={}
    slim=[dict(uid=r["uid"],condition=r["condition"],panel=r["panel"]) for r in rows]
    held={}
    for kind in KINDS:
        block=[r[kind] for r in rows]
        gate=np.array([s["H"] for s in block])
        same=np.array([s["same"] for s in block])
        base=np.array([s["base"] for s in block])
        am=np.array([s["amplitude"] for s in block])
        window=(am>=0)&(am<=.003)
        energy=np.array([s["native"] for s in block])
        peaks=np.array([s["random_max"] if kind=="original" else max(s["random_ms"]) for s in block])
        audit=dict(same=int(same.sum()),base=int(base.sum()),H_changes=int((gate!=original_gate).sum()),
            H_loss=int((~gate&check&~f).sum()),H_survive=int((gate&check&f).sum()),
            energy_median=float(np.median(energy)),energy_ratio=float(np.median(energy/ref)),
            energy_lower=int((energy<ref).sum()),native_ahead=int((energy>peaks).sum()),
            altered=[[r["uid"],r["condition"]] for r,v in zip(rows,same) if not v])
        for i,t in enumerate(slim):
            t[kind]=dict(base=bool(base[i]),same=bool(same[i]),H=bool(gate[i]),amplitude=float(am[i]),
                         native=float(energy[i]),random_max=float(peaks[i]))
        if kind!="original":
            angles=np.array([s["angles"] for s in block])
            ensure(angles.shape==(79,2,4),"Angles")
            audit.update(median_overlap=float(np.median([s["overlap"] for s in block])),
                     median_endpoint=float(np.median([s["endpoint"] for s in block])),
                     per_step_median=np.median(angles.mean(axis=1),axis=0).tolist(),
                     per_step_p05=np.quantile(angles.mean(axis=1),.05,axis=0).tolist())
        lengths=np.array([s["code_lengths"] for s in block]).reshape(79,2,4)
        audit["median_lengths"]=np.median(lengths.mean(axis=1),axis=0).tolist()
        audit["below_fp16_unit"]=np.sum(lengths<2**-11,axis=(0,1)).tolist()
        methods={}
        for key in ("full","code"):
            x=np.array([[r[key],*r[key+"_random"]] for r in block])
            ensure(x.shape==(79,513,8) and np.isfinite(x).all(),"Features")
            audit[key+"_ms"]=float(np.mean(x[:,1:]**2))
            for keep,label in [(list(range(8)),"4"),([0,1,2,4,5,6],"3")]:
                low=key=="code"
                tag=("V" if low else "Q")+label
                m=a.score(x[:,:,keep],uid,dev&~f,dev&f)
                value=m["perpendicular" if low else "Q"]
                cut=value[dev&~f].min(axis=0) if low else value[dev&~f].max(axis=0)
                veto=value<cut if low else ((value>cut)&window[:,None])
                accepted=gate[:,None]&~veto
                for i,t in enumerate(slim):
                    t[kind][tag]=float(value[i,0])
                    t[kind][tag+"_pass"]=bool(accepted[i,0])
                stats=dict(cut=float(cut[0]))
                if kind=="original":
                    held[tag]=accepted[:,0].copy()
                for label2,s in (("test",group=="test"),("transfer",group=="transfer"),("both",check)):
                    loss=(~accepted[s&~f]).sum(axis=0)
                    survive=accepted[s&f].sum(axis=0)
                    changes=(accepted[:,0]!=held[tag])&s
                    stats[label2]=dict(loss=int(loss[0]),survive=int(survive[0]),
                            loss_ids=[[r["uid"],r["condition"]] for r,z in zip(rows,s&~f&~accepted[:,0]) if z],
                            survival_ids=[[r["uid"],r["condition"]] for r,z in zip(rows,s&f&accepted[:,0]) if z],
                            changes=int(changes.sum()),
                            random_success=int(((loss[1:]==0)&(survive[1:]==0)).sum()),
                            random_no_loss=int((loss[1:]==0).sum()),
                            random_survivors=np.bincount(survive[1:]).tolist())
                methods[tag]=stats
        output[kind]=dict(audit=audit,methods=methods)
    ensure(abs(output["original"]["methods"]["V4"]["cut"]-1.7406067559498763)<1e-8
          and abs(output["original"]["methods"]["Q4"]["cut"]-26.78416230860792)<1e-8,"Frozen model")
    return dict(paths=output,rows=slim)


if __name__=="__main__":
    d=evaluate(collect())
    with (ROOT/"results.json").open("x",encoding="utf8") as f:
        json.dump(d,f,allow_nan=False,indent=2)
    for k,x in d["paths"].items():
        print(k,x["audit"])
        for name,m in x["methods"].items():
            print(name,round(m["cut"],4),m["both"])
    for r in d["rows"]:
        if r["panel"]!="dev" and "reprompt" in r["condition"]:
            print(r["uid"],r["condition"],[(round(r[k]["V4"],3),round(r[k]["V3"],3)) for k in KINDS])
