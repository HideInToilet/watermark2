"""Link each new two-state score to the archived SDXL clean or edited decision."""
import json
import math
from pathlib import Path
import sys
import numpy as np

import xl_transfer as x
from freeze import HERE,check,digest,pin,load
import two_state as ts

PROBE = "f11a5436c1f3e1086796ed1068c815504db7dde51d5a57bbc3636ac2d044c9f4"
REPLAY = "1549f9a1e8ba99336b53f217d2bf493fc70b2c8455f993f6992d39047ea20dd7"


def summarize(rows):
    expected = [(slot,a,c) for slot in range(4) for a in x.ARMS for c in x.CONDS]
    actual = [(r["identity"]["slot"],r["identity"]["arm"],r["identity"]["condition"]) for r in rows]
    check(actual==expected,"Wrong SDXL coverage")
    result = {}
    for row in rows:
        m = row["identity"]
        check(m["uid"]==x.CASES[m["slot"]] and m["script"]==PROBE and m["plan"]==ts.PLAN,
              "Sample drift")
        check(row["base"]==(row["reason"]=="accepted"),"Baseline drift")
        check(len(bytes.fromhex(m["source_sha"]))==len(bytes.fromhex(m["image"]))==32,"Missing digest")
        score = row["score"]
        if row["profile"] is not None:
            z = np.asarray(row["profile"],dtype=float)
            check(z.shape==(14,) and np.isfinite(z).all() and np.all(np.abs(z)<=1.000001),"Bad profile")
            check(math.isclose(float(z@ts.WEIGHTS),score,abs_tol=1e-7),"Score drift")
        else:
            check(score is None,"Missing features")
        check(row["keep"]==(row["base"] and score is not None and score>=ts.CUTOFF),"Decision drift")
    for a in x.ARMS:
        out = result[a] = {}
        for c in x.CONDS:
            group = [r for r in rows if r["identity"]["condition"]==c and r["identity"]["arm"]==a]
            valid = [r["score"] for r in group if r["base"] and r["score"] is not None]
            out[c] = dict(n=len(group),base=sum(r["base"] for r in group),keep=sum(r["keep"] for r in group),
                          lost=[r["identity"]["uid"] for r in group if r["base"] and not r["keep"]],
                          min_accepted_input=min(valid,default=None),max_accepted_input=max(valid,default=None),
                          unmatched=sum(not r["match"] for r in group),
                          nonzero_match_delta=sum(r["matches_delta"]!=0 for r in group))
    return result


def main():
    import run
    pin(HERE/"xl_transfer.py",PROBE)
    pin(x.E/"recovery_20261212/replay.py",REPLAY)
    sys.path.insert(0,str(x.E/"recovery_20261212"))
    import replay
    check(replay.audit(x.ROOT)["source_sha256"]==x.SUMMARY,"Gate E audit failed")
    cal = load(x.ROOT/"calibration.json",x.CAL)
    rows = []
    for slot,uid in enumerate(x.CASES):
        for arm in x.ARMS:
            for c in x.CONDS:
                path = HERE/"xl_probe"/PROBE[:16]/str(slot)/f"{arm}_{c}.json"
                r = json.loads(path.read_bytes())
                base = x.ROOT/f"confirmation/confirm-core/jobs/block_{slot}"/str(uid)/arm
                outcome = load(base/(c+".json"),r["identity"]["source_sha"])["data"]["outcome"]
                check(outcome["image_sha256"]==r["identity"]["image"],"Image mismatch")
                r["reason"] = replay.reason(arm,outcome["stats"],cal)
                rows.append(r)
    doc = dict(script=digest(Path(__file__)),probe=PROBE,archive=x.SUMMARY,calibration=x.CAL,plan=ts.PLAN,
               cutoff=ts.CUTOFF,edges=[2*a for a in ts.BANDS],rows=rows,summary=summarize(rows))
    run.publish(HERE/"xl_transfer.json",doc)
    print(json.dumps(doc["summary"],indent=2))


if __name__=="__main__":
    main()
