"""Summarize image-wise departures from the fixed random frames without treating repeats as examples."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent


def summary(docs):
    rows = [r for doc in docs for r in doc["rows"]]
    ids = np.array([r["uid"] for r in rows])
    f = np.array([r["condition"].startswith("reprompt") for r in rows])
    x = np.array([[r["z"],*r["random"]] for r in rows])
    if x.shape!=(79,513,30) or not np.isfinite(x).all():
        raise ValueError("Sampling")
    results = {}
    for space,sl in [("native",slice(20,30)),("bands",slice(0,20))]:
        e = (x[:,:,sl]**2).mean(-1)
        ahead = e[:,0] > e[:,1:].max(axis=1)
        summary = {}
        for label,mask in [("normal",~f),("reprompt",f)]+[(name,np.array([t["condition"]==name for t in rows]))
                  for name in ("clean","jpeg25","blur3","erasing25","reprompt_sd21","reprompt_sd15")]:
            summary[label] = dict(n=int(mask.sum()),sources=len(np.unique(ids[mask])),extreme=int(ahead[mask].sum()),
                      three=np.quantile(e[mask,0],[0,.5,1]).tolist())
        results[space] = dict(actual=int(ahead.sum()),max_random=float(e[:,1:].max()),
                 min_ratio=float(np.min(e[:,0]/e[:,1:].max(axis=1))),summary=summary,
                 per_image=[dict(uid=r["uid"],condition=r["condition"],panel=r["panel"],png=r["png"],
                     mean_square=float(e[i,0]),random_max=float(e[i,1:].max()),
                     random_ge=int((e[i,1:]>=e[i,0]).sum())) for i,r in enumerate(rows)])
    return results


if __name__=="__main__":
    d = summary([json.loads((ROOT/(g+".json")).read_bytes()) for g in ("dev","test","transfer")])
    with (ROOT/"contrast.json").open("x",encoding="utf8") as f:
        json.dump(d,f,indent=2,allow_nan=False)
    print({k:(t["actual"],t["min_ratio"],t["summary"]["normal"],t["summary"]["reprompt"]) for k,t in d.items()})
