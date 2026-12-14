"""Independent standard-library replay, counting each key exactly once."""
import argparse
import json
from math import exp, fsum, isclose, isfinite, lgamma, log, log1p
from pathlib import Path

from freeze import HERE, check, digest, load

PLAN = "f35fbd87263abe3bd80c6d25c83c81d38ba7455d96e3381ededb07b98197efe7"
EDITS = ("jpeg70", "blur3", "noise001", "median7", "resize05",
         "jpeg25", "noise005", "bright2", "erasing25")
CONDITIONS = ("clean", *EDITS, "s150", "s151")


def upper(k, n, alpha=.05):
    check(0 <= k <= n and 0 < alpha < 1, "Invalid binomial inputs")
    if n == 0:
        return None
    if k == n:
        return 1.0
    if not k:
        return 1 - alpha**(1/n)
    coef = [lgamma(n+1)-lgamma(i+1)-lgamma(n-i+1) for i in range(k+1)]
    lo, hi = 0., 1.
    for _ in range(52):
        x = (lo+hi)/2
        cdf = fsum(exp(a+i*log(x)+(n-i)*log1p(-x)) for i, a in enumerate(coef))
        if cdf < alpha:
            hi = x
        else:
            lo = x
    return hi


def extract(z):
    check(len(z) == 7 and all(len(b) == 22 and all(map(isfinite,b)) for b in z), "Invalid profile")
    sub = lambda idx: [r[i] for r in z for i in idx]
    terminal = sub([5])
    return dict(terminal=[fsum(terminal)/7], spectrum=terminal, two_state=terminal+sub([11]),
                trajectory=sub([5,11,12,13,14,15]), trajectory_unkeyed=sub([*range(6,11),*range(16,22)]))


def replay(r, rule, th, pc):
    check(all(type(r[k]) is bool for k in ("base", "new", "pre_base", "pre_new", "eligible",
                                         "pc_flag", "base_alert", "new_alert")), "Missing boolean")
    check(r["raw"] in ("Forged","Watermarked","Unverified","Unwatermarked"), "Unknown state")
    check(r["pc_flag"] == (r["drift"] > pc), "Wrong PC outcome")
    scores = {}
    if r["eligible"]:
        values = extract(r["profile"])
        for name, cfg in rule["readouts"].items():
            val = fsum(x*y for x,y in zip(cfg["coefficients"],values[name],strict=True))
            check(isclose(val, r["scores"][name], abs_tol=1e-7, rel_tol=1e-12), "Score mismatch")
            scores[name] = val
        check(isfinite(r["semantic"]), "Invalid semantic score")
    else:
        check(r["semantic"] is None and r["profile"] is None and not r["scores"], "Ineligible computed")
    before = r["eligible"] and r["semantic"] >= th
    check(before == (r["raw"]=="Watermarked") == r["pre_base"], "Baseline replay failed")
    base = before and not r["pc_flag"]
    veto_ok = before and scores["two_state"] >= rule["readouts"]["two_state"]["target_min"]
    check((base, veto_ok, veto_ok and base) == (r["base"],r["pre_new"],r["new"]), "Veto mismatch")
    check(r["base_alert"] == (r["raw"] == "Forged" or (before and not base)) and
          r["new_alert"] == (r["base_alert"] or (base and not veto_ok)), "Alert mismatch")
    ablation = {m: base and scores[m] >= cfg["target_min"] for m,cfg in rule["readouts"].items()}
    ablation["source_only"] = base and scores["two_state"] >= rule["readouts"]["two_state"]["source_min"]
    return {**{k:r[k] for k in ("pre_base","pre_new","base","new","base_alert","new_alert")},
            "abstain":r["raw"]=="Unverified", **ablation}


def audit(cohort, root):
    plan = load(HERE / "plan.json", PLAN)
    entries = plan["cohorts"][cohort]
    seen, clips, evidence, unit_rows = set(), set(), [], []
    check(len(entries) == (4 if cohort=="pilot" else 400), "Unit count mismatch")
    for i, source in enumerate(entries):
        folder = root / cohort / str(i)
        path = folder / "result.json"
        doc = json.loads(path.read_bytes())
        d = doc["identity"]
        bid = i+(5000 if cohort=="pilot" else 6000)
        check(d["plan"] == PLAN and d["design"] == digest(HERE/"README.md") and d["code"] == digest(HERE/"run.py")
              and d == json.loads((folder/"identity.json").read_bytes()), "Invalid identity")
        check((d["cohort"],d["index"],d["uid"],d["slot"],d["bid"]) == (cohort,i,source["uid"],i%4,bid),
              "Unit mismatch")
        check((d["threshold"], d["pc_cut"]) == (25.30360835826584, 9.120000000000061), "Work point mismatch")
        check(d["key_sha"] == digest(folder/f"keys/confirm_block_{bid}.pkl") and d["key_sha"] not in seen,
              "Key mismatch")
        seen.add(d["key_sha"])
        block = folder/f"confirm100/block_{bid}"
        arm = block/"arms/tripwire_appD_dinov2_128"
        check(doc["release"] == {"clean":digest(arm/"images/00.png"), "sibling":digest(block/"siblings/00.png")},
              "Release mismatch")
        check(set(doc["rows"]) == set(CONDITIONS), "Missing scheduled condition")
        rows = {}
        for j,c in enumerate(CONDITIONS):
            r = doc["rows"][c]
            check(r["pc_seed"] == 900000+20*bid+j, "Wrong PC seed")
            if c in ("s150","s151"):
                folder_imp = arm/"imprint_live/sibling_imprint"
                check(doc["fidelity"] == json.loads((folder_imp/"imprint_fidelity.json").read_bytes())["rows"][0]
                      and doc["fidelity"]["sha256_"+c] == digest(folder_imp/f"00_{c}.png"), "Imprint mismatch")
            rows[c] = replay(r,plan["rule"],d["threshold"],d["pc_cut"])
        check(doc["rows"]["clean"]["rgb"] not in clips, "Repeated clean release")
        clips.add(doc["rows"]["clean"]["rgb"])
        unit_rows.append(rows)
        evidence.append(dict(index=i, result_sha=digest(path), seconds=doc["seconds"], peak_bytes=doc["peak_bytes"],
             fidelity={k:v for k,v in doc["fidelity"].items() if k.startswith(("lpips","psnr","post_loss"))},
             decisions=rows))
    totals = {c:{k:sum(u[c][k] for u in unit_rows) for k in unit_rows[0][c]} for c in CONDITIONS}
    imp = totals["s150"]
    lost = sum(any(u[c]["base"] and not u[c]["new"] for c in EDITS) for u in unit_rows)
    bounds = None
    if cohort == "confirm":
        bounds = dict(risk_ratio=upper(imp["new"],imp["base"]),
                      clean_loss=upper(totals["clean"]["base"]-totals["clean"]["new"],len(entries)),
                      any_edit_loss=upper(lost,len(entries)))
    return dict(cohort=cohort, n=len(entries), audited_keys=len(seen), totals=totals,
                lost_any_edit=lost, upper95=bounds, evidence=evidence, plan_sha=PLAN, code=digest(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("pilot","confirm"), required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.cohort,HERE/PLAN[:16]), indent=2, allow_nan=False))
