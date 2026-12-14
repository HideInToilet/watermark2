"""Evaluate all finished Gate G units, with a separate balanced first-16 screen."""
import json
from pathlib import Path
from statistics import mean

import audit
from freeze import HERE, check, digest, load

ROOT = HERE / audit.PLAN[:16]
ARM = "tripwire_appD_dinov2_128"
METHODS = ("base", "new", "source_only", "terminal", "spectrum", "trajectory_unkeyed", "trajectory")


def summarize(units):
    def counts(conditions):
        sample = [u["decisions"][k] for u in units for k in conditions]
        return {"n":len(sample), **{m:sum(row[m] for row in sample) for m in METHODS}}
    totals = {k:counts([k]) for k in audit.CONDITIONS}
    totals["dist9"] = counts(audit.EDITS)
    losses = {m:sum(any(u["decisions"][k]["base"] and not u["decisions"][k][m]
                         for k in audit.EDITS) for u in units) for m in ("new","source_only")}
    risk = {m:audit.upper(totals["s150"][m],totals["s150"]["base"]) for m in ("new","source_only")}
    return dict(n=len(units), totals=totals, lost_any_edit=losses, descriptive_upper95=risk,
                mean_lpips=mean(u["lpips"] for u in units), mean_psnr=mean(u["psnr"] for u in units))


def unit(i, plan):
    folder = ROOT / "confirm" / str(i)
    bid = 6000+i
    path = folder/"result.json"
    record = json.loads(path.read_bytes())
    d = record["identity"]
    check(d == json.loads((folder/"identity.json").read_bytes()), "Identity file")
    check(d["index"] == i and d["uid"] == plan["cohorts"]["confirm"][i]["uid"]
          and d["slot"] == i%4 and d["bid"] == bid and d["cohort"] == "confirm", "Identity")
    check(d["key_sha"] == digest(folder/f"keys/confirm_block_{bid}.pkl") and d["plan"] == audit.PLAN
          and d["code"] == digest(HERE/"run.py") and d["design"] == digest(HERE/"README.md"), "Provenance")
    check((d["threshold"], d["pc_cut"]) == (25.30360835826584,9.120000000000061), "Threshold drift")
    block = folder/f"confirm100/block_{bid}"
    arm = block/"arms"/ARM
    check(record["release"] == {"clean":digest(arm/"images/00.png"),"sibling":digest(block/"siblings/00.png")},
          "Release mismatch")
    fid = record["fidelity"]
    imp = arm/"imprint_live/sibling_imprint"
    check(fid == json.loads((imp/"imprint_fidelity.json").read_bytes())["rows"][0]
          and fid["source_uid"] == d["uid"] and fid["pos"] == 0, "Wrong Imprint input")
    check(set(record["rows"]) == set(audit.CONDITIONS), "Missing condition")
    outcomes, changed = {}, []
    for j,k in enumerate(audit.CONDITIONS):
        r = record["rows"][k]
        check(r["pc_seed"] == 900000+20*bid+j, "PC seed")
        if k in ("s150","s151"):
            check(digest(imp/f"00_{k}.png") == fid["sha256_"+k], "Imprint image mismatch")
        out = audit.replay(r,plan["rule"],d["threshold"],d["pc_cut"])
        outcomes[k] = {m:out[m] for m in METHODS}
        if k in ("clean", *audit.EDITS) and out["base"] and not out["new"]:
            changed.append({"condition":k,"score":r["scores"]["two_state"],"source_only":out["source_only"]})
    return dict(index=i, sha=digest(path), decisions=outcomes, extra_rejections=changed,
                lpips=fid["lpips_s150"],psnr=fid["psnr_s150"]),d["key_sha"],record["rows"]["clean"]["rgb"]


def main():
    plan = load(HERE/"plan.json",audit.PLAN)
    indices = sorted(int(x.parent.name) for x in (ROOT/"confirm").glob("*/result.json"))
    check(indices[:16] == list(range(16)), "First 16 are incomplete")
    data = [unit(i,plan) for i in indices]
    check(len({x[1] for x in data}) == len({x[2] for x in data}) == len(data), "Duplicate key or release")
    pilot_keys = {json.loads(p.read_bytes())["key_sha"] for p in (ROOT/"pilot").glob("*/identity.json")}
    check(len(pilot_keys)==4 and not pilot_keys.intersection(x[1] for x in data), "Pilot overlap")
    evidence = [x[0] for x in data]
    return dict(scope="exploratory", plan=audit.PLAN, script=digest(Path(__file__)),
                first16=summarize(evidence[:16]), completed=summarize(evidence), units=evidence)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
