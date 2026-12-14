"""Offline bound for a common additive shift of each key's calibrated residual threshold."""
from pathlib import Path
import json

import amplitude as amp
from freeze import HERE,check,digest,load
import full_audit as full
import reprompt_audit as ra
import run

FIXED = "34e73e1ce4b3df9035779084551a6e9394f43508e609ccc8ca31cdaa5102f8b3"


def frontier(genuine,forged):
    check(genuine and forged,"Empty accepted group")
    return dict(n_genuine=len(genuine),n_fake=len(forged),min_genuine=min(genuine),max_fake=max(forged),
                leaks_if_keep_all=sum(s>=min(genuine) for s in forged),
                losses_if_reject_all=sum(s<=max(forged) for s in genuine))


def analyze(rows):
    result = {}
    for name in ("endpoint","last","path"):
        good,fake = [],[]
        for r in rows:
            m = r["identity"]
            if not r["base"] or m["condition"] not in ra.rp.CONDITIONS:
                continue
            fold = ra.FIT["folds"][str(m["block"])]
            margin = amp.margins(r["profile"],fold["rules"])[name]
            (fake if m["condition"].startswith("reprompt") else good).append(margin)
        result[name] = frontier(good,fake)
    return result


def main():
    results = {}
    for name,path,sha,fn in (("selected","reprompt_challenge.json",full.CHALLENGE,ra.summarize),
                             ("fixed","full_panel.json",FIXED,full.describe)):
        doc = load(HERE/path,sha)
        check(fn(doc["rows"],doc["pc"])==doc["summary"],"Summary mismatch")
        results[name] = analyze(doc["rows"])
    run.publish(HERE/"amplitude_limits.json",dict(script=digest(Path(__file__)),fixed=FIXED,
                selected=full.CHALLENGE,results=results))


if __name__=="__main__":
    main()
