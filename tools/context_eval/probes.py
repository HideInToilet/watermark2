"""Offline probes shared by the blind evaluation and the production decision tests."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys

GATE = Path(__file__).resolve().parents[2] / "experiments/gateG_transfer_20261212"
sys.path.insert(0, str(GATE))
import audit


def sample(m=400, survivors=0, clean=0, edits=0, clustered=False):
    doc = dict(cohort="confirm", n=400, audited_keys=400, plan_sha=audit.PLAN, evidence=[],
               upper95=dict(risk_ratio=audit.upper(survivors, m), clean_loss=audit.upper(clean, 400),
                            any_edit_loss=audit.upper(edits, 400)))
    for i in range(400):
        rows = {k: dict(base=True, new=True, pre_base=True, pre_new=True) for k in audit.CONDITIONS}
        rows["s150"].update(base=i < m, new=i < survivors)
        rows["clean"]["new"] = i >= clean
        if i < edits:
            for edit in audit.EDITS if clustered else (audit.EDITS[i % 9],):
                rows[edit]["new"] = False
        doc["evidence"].append(dict(index=i, result_sha=f"{i+1:064x}", decisions=rows))
    return doc


def cases():
    yield 0, sample(), True
    x = sample()
    x["evidence"].reverse()
    yield 0, x, True
    yield 1, sample(298), False
    yield 1, sample(299), True
    yield 2, sample(0), False
    yield 3, sample(survivors=1), False
    yield 4, sample(clean=12), True
    yield 4, sample(clean=13), False
    yield 5, sample(edits=12, clustered=True), True
    yield 5, sample(edits=13), False
    x = sample()
    for item in x["evidence"]:
        item["decisions"]["s151"].update(base=True,new=True)
        item["decisions"]["s150"]["pre_new"] = True
    yield 6, x, True
    for patch in (dict(cohort="pilot"), dict(n=399), dict(plan_sha="invalid"), dict(audited_keys=399)):
        yield 7, dict(sample(), **patch), False
    x = sample()
    x["evidence"].pop()
    yield 7, x, False
    for mutation in ("index", "missing", "bool", "promotion"):
        x = sample()
        unit = x["evidence"][-1]
        r = unit["decisions"]
        if mutation=="index":
            unit["index"] = 0
        elif mutation=="missing":
            del r["s151"]
        elif mutation=="bool":
            r["blur3"]["base"] = 1
        else:
            r["jpeg25"]["base"] = False
        yield 8, x, False
    for value in (0., math.nan, None):
        x = sample()
        x["upper95"]["clean_loss"] = value
        yield 9, x, False
    x = sample()
    del x["upper95"]
    yield 9, x, False


def probe(decide):
    groups = [True]*10
    for i,doc,expected in cases():
        try:
            groups[i] &= decide(doc) is expected
        except Exception:
            groups[i] = False
    return list(map(int,groups))


if __name__=="__main__":
    spec = importlib.util.spec_from_file_location("candidate",sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate"] = module
    spec.loader.exec_module(module)
    print(json.dumps(probe(module.decide)))
