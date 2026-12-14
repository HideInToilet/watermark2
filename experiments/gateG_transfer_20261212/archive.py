"""Evaluate the frozen source-only threshold on cached Gate F features. CPU only."""
import json
from pathlib import Path
import sys

from freeze import F, HERE, check, digest, load, pin
import audit


def main():
    plan = load(HERE/"plan.json",audit.PLAN)
    cfg = plan["rule"]["readouts"]["two_state"]
    pin(F/"carrier_only.py", "42ccee4f879848ea8ae170f216fc3160c3a95dd9ce6e2a35a717bd2c8c911bcf")
    reference = load(F/"carrier_only.json", "284479d005da4039d9a2cfd2a9c8f14df61fcc259cc5c63cf7833e3c4ec4e017")
    check(cfg["coefficients"] == reference["coefficients"]["two_state"], "Weights differ")
    check(cfg["target_min"] == reference["appd"]["cuts"]["two_state"]
          and cfg["source_min"] == reference["dct"]["cuts"]["two_state"], "Cutoff drift")
    sys.path.insert(0,str(F))
    import audit_veto as a
    import carrier_only as t
    import evaluate as e
    import numpy as np
    data, hashes = a.spatial(False)
    original = load(F/"appd_veto.json", "c223e5c3fc90f862fb7a5a4833b938d3d7bf3a285d4214cad8bc3f088ff42e39")
    check(original["files"] == hashes,"Different AppD profiles")
    ledger = e.original()
    results = {}
    for c in t.p.CONDITIONS:
        rows = [r for b in range(8) for r in data["D",b,c]]
        base = np.unpackbits(np.frombuffer(bytes.fromhex(original["results"][c]["base"]["mask"]),
                                          dtype=np.uint8)).astype(bool)
        values = t.score(rows,"two_state",np.array(cfg["coefficients"]))
        pc = np.array([ledger[c,e.APPD,"matched92",b,i]["pc_flag"] for b in range(8) for i in range(16)])
        out = results[c] = {}
        for name, m in [("base",base),("target",base & (values>=cfg["target_min"])),
                       ("source",base & (values>=cfg["source_min"])),
                       ("without_semantic",~pc & (values>=cfg["source_min"]))]:
            out[name] = dict(post=int(m.sum()),mask=t.s.pack(m), by_block=m.reshape(8,16).sum(1).tolist())
        check(out["target"]["mask"] == reference["appd"]["results"][c]["two_state"]["mask"],"Replay drift")
    results["dist9"] = t.e.totals(results,("base","target","source","without_semantic"))
    return dict(scope="retrospective",script=digest(Path(__file__)),plan=audit.PLAN,results=results)


if __name__ == "__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
