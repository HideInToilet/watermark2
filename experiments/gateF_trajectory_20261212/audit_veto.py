"""Check full archived decisions, RGB digests and the monotone veto."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

import evaluate as e
from evaluate import require
import probe as p
import supplement
import transfer as t
import veto


def spatial(partial):
    data, hashes = {}, {}
    for slot in range(4):
        for k, b, c, pos in t.jobs(slot):
            path = t.ROOT / f"{k}_{b}_{c}.json"
            if partial and not path.exists():
                continue
            rec = p.read(path)
            rows = rec.pop("rows")
            require(rec == dict(cohort=k, block=b, slot=slot, condition=c,
                    key_sha=p.digest(p.location(k, b)[1]), code_sha=p.digest(Path(t.__file__)),
                    panel_sha=t.PIN), "Transfer provenance mismatch")
            require([x["pos"] for x in rows] == pos, "Incorrect transfer row order")
            for x in rows:
                require(type(x["eligible"]) is bool and type(x["accepted"]) is bool and
                        x["eligible"] == ("profile" in x) == ("semantic" in x), "Eligibility mismatch")
                if x["eligible"]:
                    require(np.isfinite(x["semantic"]), "Bad semantic score")
                    veto.stats(x["profile"])
            data[k, b, c] = rows
            hashes[path.name] = p.digest(path)
    if not partial:
        require(set(hashes) == {x.name for x in t.ROOT.iterdir()}, "Unexpected files")
    return data, hashes


def audit_rgb(data, arm):
    sys.path.insert(0, str(p.D / "gatec_compat"))
    p.pin(p.D / "gatec_compat/stageC1_confirm100_runner.py",
          "b820da255d4ebccd0e25f1276948f4b8b88a8d0b75015fce1d5239485d87d5f2")
    import stageC1_confirm100_runner as c1
    n = 0
    ids = {}
    keys = {}
    for (k, b, c), rows in data.items():
        folder, key = p.location(k, b)
        keys[k, b] = p.digest(key)
        if arm == e.APPD:
            folder = t.folder(k, b)
        if k != "cal":
            meta = p.read(folder / "prep_meta.json")["rows"]
            for x in rows:
                r = meta[x["pos"]]
                ids[k, b, x["pos"]] = (r["dataset"], str(r["source_uid"]))
        entries = p.inputs(c1, folder, k, c, [x["pos"] for x in rows])
        require([(x["pos"], x["rgb"]) for x in rows] == [(i, h) for i, _, h in entries],
                "Image digest mismatch")
        n += len(rows)
    require(len(set(keys.values())) == len(keys), "Repeated key file")
    require(len(set(ids.values())) == len(ids), "Repeated source")
    orig = e.original()
    for (k, b, i), (_, uid) in ids.items():
        if k == "D":
            require(str(orig["clean", arm, "matched92", b, i]["source_uid"]) == uid, "Identity drift")
    return {"rgb_checked": n, "unique_key_files": len(keys), "unique_noncal_sources": len(ids)}


def summary(data, arm, hashes, partial):
    orig = e.original()
    cal = data["cal", 0, "clean"]
    cuts = veto.thresholds(cal)
    th = p.read(p.pin(p.D / "frozen/cal64_frozen_thresholds.json",
        "58aa4fdce6416d7352633d1e93c968a6d8d2d914313c2971e51ebcece71e6eba"))
    threshold = th["operating_points"]["plain_ddim50"][arm]["matched92"]["threshold"]
    results, intervals = {}, {}
    for c in p.CONDITIONS:
        if partial and not all(("D", b, c) in data for b in range(8)):
            continue
        rows = [r for b in range(8) for r in data["D", b, c]]
        ledger = [orig[c, arm, "matched92", b, i] for b in range(8) for i in range(16)]
        masks = veto.paired(rows, ledger, cuts)
        item = results[c] = {}
        for k, mask in masks.items():
            require(not (mask & ~masks["base"]).any(), "Veto promoted a negative")
            item[k] = {"post": int(mask.sum()), "mask": supplement.pack(mask),
                       "by_block": mask.reshape(8, 16).sum(1).tolist()}
        item["pre_disagreements"] = sum(int((r["eligible"] and r["semantic"] >= threshold)
            != l["pre_pc_accept"]) for r, l in zip(rows, ledger, strict=True))
        item["newly_ineligible_positives"] = sum(int(l["post_pc_accept"] and not r["eligible"])
            for r, l in zip(rows, ledger, strict=True))
    if set(p.EDITS) <= results.keys():
        results["dist9"] = e.totals(results, ["base", *cuts])
    for c in ("clean", *p.IMPRINT, "dist9"):
        if c in results:
            r = results[c]
            intervals[c] = e.contrast(r["joint"]["by_block"], r["base"]["by_block"],
                                      144 if c == "dist9" else 16)
    return dict(arm=arm, partial=partial, thresholds=cuts, results=results, joint_minus_base=intervals,
                cal_eligible=sum(x["eligible"] for x in cal), files=hashes,
                audit={} if partial else audit_rgb(data, arm), code=p.digest(Path(__file__)),
                veto_sha=p.digest(Path(veto.__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("dct", "appd"), required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    arm = p.ARM if args.arm == "dct" else e.APPD
    data, hashes = (e.load if arm == p.ARM else spatial)(args.partial)
    print(json.dumps(summary(data, arm, hashes, args.partial), indent=2, allow_nan=False))
