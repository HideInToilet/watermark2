"""Compare frozen blind readouts under arithmetic replays, keeping each query as the unit."""
from pathlib import Path
import json,sys
import numpy as np
from hashlib import sha256
ROOT = Path(__file__).resolve().parent
I = ROOT.parent/"gateI_blind_20261214"
J = ROOT.parent/"gateJ_transfer_20261214"
N = ROOT.parent/"gateN_local_20261215"
sys.path.insert(0,str(I))
import analysis as a
from analysis import ensure,verified
PLAN = "3d4b2ece0b4a81175bf2587f9b304f7cec87877f07d697cff3a0762f415e4dd8"
KINDS = ("original","batch8","open32","mixed","fp32","rounded")


def read(p,name="results"):
    return json.loads((p/(name+".json")).read_bytes())


def settings():
    j = verified(J/"plan.json","3af9e06b59e89e641adc714a31bec35c7e549c9dc90710b71e4d2af76d9484fe")
    raw = verified(I/"measurements.json",j["training"]["measurements.json"])
    scores = verified(I/"results.json",j["training"]["results.json"])
    st = a.Study(a.validate(raw))
    w = a.weights(st.ids,st.dev&~st.f)
    x = st.array("full")[:,0]
    mu = w@x
    sd = np.sqrt(w@((x-mu)**2))
    old = {r["png"]:(r["gate_h"],s["full_Q"],s["code_perpendicular"]) for r,s in zip(raw["rows"],scores["scores"],strict=True)}
    old.update({r["png"]:(r["H"],r["Q"],r["V"]) for r in read(J)["rows"] if r["base"]})
    return mu,sd,scores["methods"]["full_Q"]["cut"],j["calibration"],old


def evaluate():
    for k,h in verified(ROOT/"plan.json",PLAN).items():
        ensure(sha256((ROOT/k).read_bytes()).hexdigest()==h,"Pin")
    mu,sd,upper,cal,ref = settings()
    old = {r["png"]:r for r in read(N,"contrast")["native"]["per_image"]}
    out = []
    for group in ("test","transfer"):
        d = read(ROOT,group)
        ensure(d["group"]==group and d["plan"]==PLAN and len(d["rows"])==4,"Coverage")
        for item in d["rows"]:
            p = item["png"]
            ensure(item["plan"]==PLAN and tuple(item["variants"])==KINDS,"Conditions")
            ensure((item["uid"],item["condition"])==(old[p]["uid"],old[p]["condition"]),"Identity")
            for k,r in item["variants"].items():
                q = float(np.sum(((np.array(r["full"])-mu)/sd)**2))
                z = (np.array(r["code"])-cal["mean"])/cal["rms"]
                v = float(z@z-(z@cal["axis"])**2)
                native = float(np.mean(np.square(r["native"])))
                if k=="original":
                    ensure(r["trace"]["max_start_error"]==0 and r["base"] and r["same"],"Replay")
                    ensure(r["H"]==ref[p][0] and abs(q-ref[p][1])<1e-7 and abs(v-ref[p][2])<1e-7,"Scores")
                    ensure(abs(native-old[p]["mean_square"])<1e-6,"Native")
                row = dict(uid=item["uid"],condition=item["condition"],variant=k,
                        original_accepted=bool(r["base"]),same=r["same"],H=r["H"],
                        high_Q_pass=bool(r["H"] and (r["amplitude"]>.003 or q<=upper)),
                        low_V_pass=bool(r["H"] and v>=cal["cut"]),
                        q=q,v=v,native=native,random_max=max(r["random_ms"]),
                        random_ge=sum(t>=native for t in r["random_ms"]),
                        endpoint=r["relative"][-1],max_displacement=max(r["relative"]),
                        code_mean_overlap=float(np.mean(r["overlap"]["code"])),
                        min_cos=float(min(r["angles"]["code"])),min_length=float(min(r["lengths"]["code"])),
                        step_cosine=np.asarray(r["angles"]["code"]).reshape(2,4).mean(axis=0).tolist())
                out.append(row)
    summary={}
    base=[r for r in out if r["variant"]=="original"]
    ensure(len(base)==len(set((r["uid"],r["condition"]) for r in base))==8,"Query count")
    for kind in KINDS:
        x=[r for r in out if r["variant"]==kind]
        def med(key):
            return float(np.median([r[key] for r in x]))
        changes={k:sum(r[k]!=s[k] for r,s in zip(x,base)) for k in ("H","high_Q_pass","low_V_pass")}
        summary[kind]=dict(same=sum(t["same"] for t in x),original_accepted=sum(t["original_accepted"] for t in x),
            median_endpoint=med("endpoint"),median_overlap=med("code_mean_overlap"),min_cosine=min(r["min_cos"] for r in x),
            per_step=np.median([r["step_cosine"] for r in x],axis=0).tolist(),
            native_ahead=sum(t["random_ge"]==0 for t in x),median_native=med("native"),
            median_native_ratio=float(np.median([r["native"]/s["native"] for r,s in zip(x,base)])),
            max_delta_Q=max(abs(r["q"]-s["q"]) for r,s in zip(x,base)),
            max_delta_V=max(abs(r["v"]-s["v"]) for r,s in zip(x,base)),changed=changes)
    return dict(summary=summary,rows=out)


if __name__=="__main__":
    d=evaluate()
    with (ROOT/"results.json").open("x",encoding="utf8") as f:
        json.dump(d,f,indent=2,allow_nan=False)
    for k,v in d["summary"].items():
        print(k,v)
    for r in d["rows"]:
        if "reprompt" in r["condition"]:
            print(r["uid"],r["condition"],r["variant"],r["H"],round(r["v"],3),round(r["native"],2),r["random_ge"])
