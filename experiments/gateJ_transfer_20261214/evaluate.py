"""Apply frozen conditions to the eight fresh independent source-key pairs."""
import json
import sys
from pathlib import Path
import numpy as np
import fresh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(fresh.I))
import analysis as a
import sensitivity as s
from analysis import ensure, verified

PLAN = "3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe"
CONDS = ("clean","jpeg25","blur3","erasing25","reprompt_sd21","reprompt_sd15")


def collect(panel_digest):
    import run
    path = ROOT/PLAN[:16]
    panel = verified(path/"panel.json",panel_digest)
    bundles = []
    for batch in panel["batches"]:
        for unit in batch["units"]:
            m = unit["id"]
            data = json.loads((path/str(m["group"])/str(m["slot"])/"blind.json").read_bytes())
            ensure(data["receipt"]==unit["receipt"] and data["plan"]==PLAN,"Receipt")
            bundles += data["rows"]
    out = path/"blind_all.json"
    run.publish(out,dict(plan=PLAN,panel=panel_digest,rows=bundles))
    return fresh.digest(out)


def training(plan,folder):
    def read(name):
        return verified(folder/name,plan["training"][name])
    history = a.Study(a.validate(read("measurements.json")))
    extra = read("controls.json")["rows"][:56]
    ensure(all(x["png"]==y["png"] for x,y in zip(extra,history.rows)),"Control alignment")
    random = np.asarray([v["random"] for v in extra])
    codes = history.array("code")
    w = a.weights(history.ids,history.fit & ~history.f)
    wf = a.weights(history.ids,history.fit & history.f)
    def params(x):
        mu = np.einsum("i,ijk->jk",w,x)
        sd = np.maximum(np.sqrt(np.einsum("i,ijk->jk",w,(x-mu)**2)),1e-8)
        z = (x-mu)/sd
        u = np.einsum("i,ijk->jk",wf,z)
        u /= np.linalg.norm(u,axis=1,keepdims=True)
        normal = z[history.fit & ~history.f]
        v = (normal**2).sum(axis=2)-np.einsum("ijk,jk->ij",normal,u)**2
        return mu,sd,u,v.min(axis=0)
    cal = plan["calibration"]
    for obs,key in zip(params(codes),("mean","rms","axis","cut")):
        ensure(np.allclose(obs[0],cal[key],rtol=0,atol=1e-12),"Calibration drift")
    ensure(read("ablation.json")["cut"]==cal["cut"],"Low cut")
    def normalize(x):
        x = x[:,0,:]
        mu = w @ x
        sd = np.sqrt(w @ ((x-mu)**2))
        return mu,sd
    return (params(random),normalize(history.array("full")),normalize(codes),
            read("sensitivity.json"),read("results.json")["methods"])


def verify_panel(panel, data, cfg):
    ensure(panel["plan"]==PLAN and data["plan"]==PLAN,"Plan")
    units = [u for b in panel["batches"] for u in b["units"]]
    ensure(len(units)==8 and len({u["id"]["key"] for u in units})==8,"Independent keys")
    ensure(len(data["rows"])==48 and len({r["png"] for r in data["rows"]})==48,"Image coverage")
    for i,u in enumerate(units):
        m = u["id"]
        ensure(m["uid"]==cfg["sources"][i]["uid"] and m["reprompt"]==8+i,"Order")
        for j,cond in enumerate(CONDS):
            r = data["rows"][i*6+j]
            item = u["arms"]["full"][cond]
            expect = item["row"]
            ensure((r["uid"],r["condition"],r["png"],r["base"])==
                   (m["uid"],cond,item["png"],expect["raw"]["accept"]),"Mismatch")
            if not r["base"]:
                ensure("features" not in r,"Negative scored")
                continue
            ensure(not expect["pc"] and abs(r["semantic"]-expect["raw"]["score"])<1e-6,"Semantic")
            ensure(np.isfinite([r[k] for k in ("early","amplitude","late")]).all(),"Margins")
            ensure(r["gate_h"]==(r["early"]>=0 and r["amplitude"]>=0 and
                   (r["amplitude"]>.003 or r["late"]<=.06)),"Gate H")
            if "unavailable" not in r:
                ensure(np.shape(r["random"])==(512,8) and np.isfinite(r["random"]).all(),"Controls")
                for k in ("code","full","geometry"):
                    ensure(np.shape(r["features"][k])==(8,) and np.isfinite(r["features"][k]).all(),"Reads")
    return units


def apply(row,params,cal):
    rand,full,code,extra,out = params
    base = row["base"]
    h = row.get("gate_h",False)
    rec = {k:v for k,v in row.items() if k not in ("random","features","diagnostics","gate_h")}
    rec.update(H=h,V_only=base,J=h,J_window=h,I=h,code37=h,geometry37=h)
    if not base or "unavailable" in row:
        return rec,np.full(512,h,dtype=bool)
    f = row["features"]
    win = 0<=row["amplitude"]<=.003
    z = (np.array(f["code"])-cal["mean"])/cal["rms"]
    u = np.array(cal["axis"])
    v = float(z @ z-(z @ u)**2)
    c37 = float((((np.array(f["code"])-code[0])/code[1])[[0,4]]**2).sum())
    q = float((((np.array(f["full"])-full[0])/full[1])**2).sum())
    geom = extra["geometry"]["fit"]
    linear = float(((np.array(f["geometry"])[[0,4]]-geom["mu"])/geom["sd"]) @ geom["direction"])
    rec.update(V=v, V_only=v>=cal["cut"], J=h and v>=cal["cut"],
               J_window=h and (not win or v>=cal["cut"]), Q=q,
               I=h and (not win or q<=out["full_Q"]["cut"]),
               code37_Q=c37, code37=h and c37>=extra["code"]["code_37_Q"]["low"],
               geom_L=linear,geometry37=h and (not win or linear<=geom["cut"]))
    mu,sd,u,cut = rand
    rz = (np.array(row["random"])-mu)/sd
    rv = np.sum(rz*rz,axis=1)-np.sum(rz*u,axis=1)**2
    return rec,(rv>=cut)&h


def summarize(records, random):
    normal = np.array([r["condition"] in CONDS[:4] for r in records])
    h = np.array([r["H"] for r in records])
    base = np.array([r["base"] for r in records])
    ensure(all(not r["J"] or r["H"] for r in records),"Non-monotone")
    table = {}
    for k in ("base","H","J","J_window","I","code37","geometry37","V_only"):
        mask = np.array([r[k] for r in records])
        table[k] = {c:sum(r[k] for r in records if r["condition"]==c) for c in CONDS}
        table[k].update(normal=int(mask[normal].sum()),forged=int(mask[~normal].sum()),
             loss_sources=len({r["uid"] for r in records if r["base"] and not r[k] and r["condition"] in CONDS[:4]}),
             surviving_sources=len({r["uid"] for r in records if r[k] and r["condition"] in CONDS[4:]}))
    survivors = random[~normal].sum(axis=0)
    loss = base[normal].sum()-random[normal].sum(axis=0)
    evaluable = bool((h & ~normal).any())
    match = int(((survivors==0)&(loss==0)).sum()) if evaluable else None
    advance = (evaluable and table["J"]["normal"]==table["base"]["normal"] and
               table["J"]["forged"]==0 and match<.05*512)
    return dict(methods=table,evaluable=evaluable,advance=advance,
                random_zero_loss_zero_survivors=match,
                random_survivors_histogram=np.bincount(survivors).tolist(),
                random_losses_histogram=np.bincount(loss).tolist(),
                fallback=sum("unavailable" in r for r in records),rows=records)


def evaluate(folder,pin,blind_pin,old):
    plan = verified(ROOT/"plan.json",PLAN)
    for path,expected in plan["files"].items():
        ensure(fresh.digest(ROOT/path)==expected,"File drift "+path)
    panel = verified(folder/"panel.json",pin)
    data = verified(folder/"blind_all.json",blind_pin)
    ensure(data["panel"]==pin,"Bundle drift")
    units = verify_panel(panel,data,verified(ROOT/"sources.json",fresh.SOURCE))
    params = training(plan,old)
    pairs = [apply(r,params,plan["calibration"]) for r in data["rows"]]
    summary = summarize([r for r,_ in pairs],np.stack([v for _,v in pairs]))
    summary["comparators"] = {k:{c:sum(u["arms"][k][c]["row"]["raw"]["accept"]
                                for u in units) for c in CONDS} for k in ("full","dct","appd","projected")}
    summary.update(panel=pin,blind=blind_pin,plan=PLAN)
    return summary


if __name__=="__main__":
    fresh.verify(PLAN)
    import run
    path = ROOT/PLAN[:16]
    pin = sys.argv[1]
    blind = collect(pin)
    # Use the exact same historical calibration as the locked low-tail analysis.
    results = evaluate(path,pin,blind,ROOT/"training")
    run.publish(path/"results.json",results)
    print("RESULT",fresh.digest(path/"results.json"),blind)
    print(json.dumps({k:v for k,v in results.items() if k!="rows"}))
