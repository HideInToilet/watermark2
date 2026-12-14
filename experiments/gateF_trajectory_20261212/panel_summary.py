"""Reconcile paired P1 clean decisions and exact extra-rejection bounds."""
from pathlib import Path
import json

import numpy as np
from scipy.stats import beta

import audit_veto
import evaluate as e
from evaluate import require
import panel
import probe as p
import supplement
import transfer
import veto


def collect(items):
    files = {}
    arms = {p.ARM: [], e.APPD: []}
    for slot in range(4):
        arm = p.ARM if slot < 2 else e.APPD
        for first, stop in panel.batches(slot):
            path = panel.ROOT / f"{slot}_{first}.json"
            doc = p.read(path)
            files[path.name] = p.digest(path)
            rows = doc.pop("rows")
            require(len(rows) == stop - first and len(arms[arm]) == first, "Batch size mismatch")
            require(doc == dict(arm=arm, slot=slot, first=first, frozen=panel.FROZEN, code=transfer.PIN,
                                images=[x[arm][1] for x in items[first:stop]]), "Provenance mismatch")
            for r in rows:
                require(type(r["eligible"]) is bool and bool(r["veto_stats"]) == r["eligible"] and
                        np.isfinite(list(r["veto_stats"].values())).all(), "Invalid panel readout")
                if arm == p.ARM:
                    require(all(len(x) == 3 and all(type(v) is bool and (not v or r["eligible"]) for v in x)
                                and x == sorted(x) for x in r["accepted"].values()), "Non-monotone cutoff")
                else:
                    require(type(r["accepted"]) is bool and (not r["accepted"] or r["eligible"]), "Bad acceptance")
            arms[arm].extend(rows)
    require(set(files) == {f.name for f in panel.ROOT.iterdir()}, "Unexpected panel files")
    return arms, files


def loss(base, after):
    require(len(base) == len(after) == 1000 and not (after & ~base).any(), "Veto inverted a decision")
    k = int((base & ~after).sum())
    return {"extra_rejections": k, "upper95": 1.0 if k == 1000 else float(beta.ppf(.95, k+1, 1000-k))}


def main():
    p.pin(Path(panel.__file__), transfer.PIN)
    frozen, cutoff, _ = panel.params()
    items, _, samples = panel.inventory()
    arms, files = collect(items)
    cal = {"dct": e.load(False)[0]["cal",0,"clean"], "appd": audit_veto.spatial(True)[0]["cal",0,"clean"]}
    cuts = {k: veto.thresholds(rows) for k, rows in cal.items()}
    a, d = arms[e.APPD], arms[p.ARM]
    masks = {"appd": np.array([r["accepted"] for r in a]), "appd_eligible": np.array([r["eligible"] for r in a]),
             "dct_eligible": np.array([r["eligible"] for r in d])}
    for name in frozen["cuts"]:
        for i, n in enumerate((47, 49, 50)):
            masks[f"{name}_{n}"] = np.array([r["accepted"][name][i] for r in d])
    nested = {}
    for k, rows, base in (("dct", d, "semantic_47"), ("appd", a, "appd")):
        for name, th in cuts[k].items():
            after = masks[base] & np.array([r["veto_stats"].get(name, -np.inf) >= th for r in rows])
            masks[k+"_"+name] = after
            nested[k+"_"+name] = loss(masks[base], after)
    ref = masks["appd"]
    results = {k: dict(accepted=int(v.sum()), candidate_only=int((v & ~ref).sum()),
                       appd_only=int((~v & ref).sum()), mask=supplement.pack(v)) for k,v in masks.items()}
    groups = p.read(p.pin(p.D / "frozen_manifest.json",
        "10778ba656f22eac4921be21348fbe561c59e60818dd8bee83df0b957981ec98"))["cohorts"]
    def norm(x):
        return " ".join(x.get("prompt", "").lower().split())
    overlap = {k: {"ids": len({str(x["image_id"]) for x in samples} & {str(x["uid"]) for x in rows}),
                   "prompts": len({norm(x) for x in samples} & {norm(x) for x in rows})}
               for k, rows in groups.items()}
    return dict(n=1000, keys=1, post_pc=False, cuts=cuts, appd_threshold=cutoff, overlap=overlap,
                nested=nested, results=results, files=files, panel_sha=transfer.PIN,
                script_sha=p.digest(Path(__file__)), frozen_sha=panel.FROZEN)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
