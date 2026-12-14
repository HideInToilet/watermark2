"""CPU-only audit of four release comparisons and cached semantic thresholds on 196."""
import json
from pathlib import Path
import sys

import numpy as np

import rebind
import run
from freeze import HERE,F,check,digest,load,pin


def compare():
    diag = load(HERE/"diagnostic.json",rebind.DIAG)
    final = load(HERE/"rebind4.json","390311392e2e09e2a09602fc2ce43064ec18cefadaf62098c89f29d331725813")
    projected = digest(HERE/"projected.py")
    results = []
    for ref,trial in zip(diag["rows"],final,strict=True):
        i = ref["index"]
        folder = HERE/"projected4"/projected[:16]/str(i)
        saved = HERE/"rebind4"/trial["script"][:16]/str(i)
        check(json.loads((saved/"result.json").read_bytes()) == trial, "Rebind trial drift")
        pin(saved/"selected.png", trial["selected_png"])
        doc = json.loads((folder/"result.json").read_bytes())
        check(doc["index"] == trial["index"] == i and doc["script"] == projected and
              doc["source_sha"] == trial["source_sha"] == ref["source_sha"], "Identity mismatch")
        for k,r in doc["rows"].items():
            pin(folder/(k+".png"),r["png"])
        results.append(doc)
    return results


def neutral():
    plan, th, _ = run.inspect()
    rule = plan["rule"]["readouts"]["two_state"]
    archived = load(HERE/"archive.json","4c851b66257a72528f7b91542856291a72b193bab20fe5d4957f048db8457146")
    sys.path.insert(0,str(F))
    import audit_veto as a
    import carrier_only as t
    import evaluate as e
    data,hashes = a.spatial(False)
    original = load(F/"appd_veto.json","c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39")
    check(original["files"] == hashes, "Cache drift")
    ledger = e.original()
    table = {}
    for c in t.p.CONDITIONS:
        rows = [r for b in range(8) for r in data["D",b,c]]
        pc = np.array([ledger[c,e.APPD,"matched92",b,i]["pc_flag"] for b in range(8) for i in range(16)])
        geom = t.score(rows,"two_state",np.asarray(rule["coefficients"]))
        keep = ~pc & (geom >= rule["source_min"])
        sem = np.array([r["semantic"] if r["eligible"] else -np.inf for r in rows])
        fixed,neutral = keep & (sem >= th), keep & (sem >= 0.)
        check(t.s.pack(fixed)==archived["results"][c]["source"]["mask"], "Original decisions changed")
        extra = [dict(id=int(j),semantic=float(sem[j]),geometry=float(geom[j])) for j in np.flatnonzero(neutral & ~fixed)]
        table[c] = dict(fixed=int(fixed.sum()),zero=int(neutral.sum()),extra=extra)
    return table


if __name__=="__main__":
    run.publish(HERE/"binding_audit.json",dict(script=digest(Path(__file__)),projected=compare(),neutral=neutral()))
