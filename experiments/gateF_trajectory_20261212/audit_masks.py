"""Read-only audit of the public binary decision masks using the standard library."""
from hashlib import sha256
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent
EDITS = ("jpeg70", "blur3", "noise001", "median7", "resize05",
         "jpeg25", "noise005", "bright2", "erasing25")


def read(name):
    return json.loads((BASE / name).read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(name, digest):
    check(sha256((BASE / name).read_bytes()).hexdigest() == digest, name)


def mask(value, n=128):
    check(len(value) * 4 == n and len(bytes.fromhex(value)) == n // 8, "Invalid bit mask")
    return int(value, 16)


def verify_counts(row, bits):
    check(bits.bit_count() == row["post"], "Count mismatch")
    check([((bits >> i) & 65535).bit_count() for i in range(112,-1,-16)] == row["by_block"],
          "Block mismatch")


def verify_edit_totals(table, methods):
    for method in methods:
        values = [table[c][method]["post"] for c in EDITS]
        total = table["dist9"][method]
        check(sum(values) == total["post"] and min(values) == total["worst_post"]
              and total["n"] == 1152, "Edited totals differ")
        check(total["by_block"] == [sum(table[c][method]["by_block"][i] for c in EDITS)
                                    for i in range(8)], "Edited blocks differ")


def verify_primary():
    doc, ext = read("results.json"), read("supplement.json")
    check(doc["scope"] == "retrospective" and not doc["partial"] and len(doc["files"]) == 270, "Incomplete")
    for code, key in [("evaluate", "analysis"), ("schedule", "schedule"), ("probe", "probe")]:
        pinned(code + ".py", doc[key+"_sha"])
    pinned("analytic.py", ext["analytic_sha"])
    pinned("supplement.py", ext["script_sha"])
    pinned("frozen.json", ext["frozen_sha"])
    frozen = read("frozen.json")
    check(frozen["weights"] == doc["fitted_weights"], "Weight mismatch")
    for k, th in doc["cutoffs"].items():
        check(frozen["cuts"][k]["47"] == th and doc["calibration"]["clean"][k] == 47, "Threshold mismatch")
    results = doc["results"]
    check(len(ext["pre_masks"]) == 25 and set(ext["pre_masks"]) == set(results) - {"dist9"}, "Missing condition")
    for c, rec in ext["pre_masks"].items():
        table = results[c]
        pc, eligible = mask(rec["pc"]), mask(rec["eligible"])
        verify_counts(table["eligibility_ceiling"], eligible & ~pc)
        for k in frozen["cuts"]:
            raw, loose, loosest = map(mask, rec[k])
            check(not ((raw & ~loose) | (loose & ~loosest) | (loosest & ~eligible)), "Nonmonotone scores")
            if k in doc["cutoffs"]:
                verify_counts(table[k], raw & ~pc)
                check(table[k]["pre"] == raw.bit_count() and table[k]["flags"] == pc.bit_count(), "Pre-PC")
        for arm in ("dct", "appd"):
            verify_counts(table[arm+"_matched92"], mask(rec[arm]))
    verify_edit_totals(results, results["dist9"])
    return doc, ext


def verify_veto(arm, doc, ext):
    v = read(arm + "_veto.json")
    check(not v["partial"] and v["audit"]["rgb_checked"] == (4180 if arm == "dct" else 3250), "RGB count")
    check(len(v["files"]) == (270 if arm == "dct" else 201), "Incomplete files")
    pinned("audit_veto.py", v["code"])
    pinned("veto.py", v["veto_sha"])
    if arm == "dct":
        check(v["files"] == doc["files"], "Different DCT input")
    for c, rec in ext["pre_masks"].items():
        entry = v["results"][c]
        raw = mask(rec[arm])
        check(raw == mask(entry["base"]["mask"]), "Baseline changed")
        for k in ("base", *v["thresholds"]):
            out = mask(entry[k]["mask"])
            check(out & ~raw == 0, "New acceptance")
            verify_counts(entry[k], out)
    verify_edit_totals(v["results"], ("base", *v["thresholds"]))
    return v


def verify_carrier(arm, baseline):
    result = read("carrier_only.json")
    check(not result["partial"], "Partial carrier study")
    pinned("carrier_only.py", result["analysis_sha"])
    study = result[arm]
    methods = result["coefficients"].keys()
    check(set(methods) == set(study["cuts"]), "Threshold inventory")
    if arm == "appd":
        plan = json.loads((BASE.parent/"gateG_transfer_20261212"/"plan.json").read_bytes())
        for k, cfg in plan["rule"]["readouts"].items():
            check(cfg["coefficients"] == result["coefficients"][k] and
                  cfg["target_min"] == study["cuts"][k] and
                  cfg["source_min"] == result["dct"]["cuts"][k], "Transfer parameter mismatch")
    check(study["results"].keys() == baseline["results"].keys(), "Condition inventory")
    for condition, entry in study["results"].items():
        if condition == "dist9":
            continue
        check(entry.keys() == methods, "Method inventory")
        raw = mask(baseline["results"][condition]["base"]["mask"])
        for rec in entry.values():
            out = mask(rec["mask"])
            check(out & ~raw == 0, "Carrier veto promoted a rejection")
            check(out.bit_count() <= rec["veto_alone"] <= 128, "Invalid veto count")
            verify_counts(rec, out)
    verify_edit_totals(study["results"], methods)


def verify_panel():
    x = read("panel_summary.json")
    pinned("panel_summary.py", x["script_sha"])
    pinned("panel.py", x["panel_sha"])
    pinned("frozen.json", x["frozen_sha"])
    check(x["keys"] == 1 and x["n"] == 1000 and not x["post_pc"] and len(x["files"]) == 252, "P1 scope")
    masks = {k: mask(v["mask"], 1000) for k,v in x["results"].items()}
    for k, bits in masks.items():
        rec = x["results"][k]
        check((bits.bit_count(), (bits & ~masks["appd"]).bit_count(), (masks["appd"] & ~bits).bit_count())
              == (rec["accepted"], rec["candidate_only"], rec["appd_only"]), "P1 pair mismatch")
    for k, row in x["nested"].items():
        base = masks["appd" if k.startswith("appd_") else "semantic_47"]
        check(masks[k] & ~base == 0, "P1 promoted a negative")
        n = (base & ~masks[k]).bit_count()
        check(n == row["extra_rejections"], "P1 loss count")
        u = row["upper95"]
        if n < 1000:
            prob = sum(math.comb(1000, i) * u**i * (1-u)**(1000-i) for i in range(n+1))
            check(abs(prob - .05) < 1e-8, "P1 confidence bound")
    return x


if __name__ == "__main__":
    main, extra = verify_primary()
    for name in ("dct", "appd"):
        report = verify_veto(name, main, extra)
        verify_carrier(name, report)
        print(name, report["audit"])
    print("P1", verify_panel()["nested"])
