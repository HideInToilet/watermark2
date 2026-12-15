"""Offline replay of previously published conditions. Retain panel and selection strata."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import late, frontier
else:
    import late
    import frontier

HERE = Path(__file__).resolve().parent
G = HERE.parent / "gateG_transfer_20261212"
PINS = {
    "amplitude_fit": "76186619acc099e6bee6e4ef29370e03fe131a530accdddd649b8fa6757a0f4e",
    "amplitude_archive": "49e7b9ebba10682e416b600098e71e82325c3d74e30082722b0ca1d19ebc8ec4",
    "full_panel": "34e73e1ce4b3df9035779084551a6e9394f43508e609ccc8ca31cdaa5102f8b3",
    "reprompt_challenge": "6f23c6a7561332d4d3e58a09653f105cbe16d908db416a668a84d21fa1251348",
    "heldout": "b6d0466479786120a1f0c2ac438baa702aa886b171661c62a7c75dfd175b7e96",
    "draft_results8": "bb4c3100cb7172ef5bea43cf50c2a97004eac6e29f2b65d4aabbdf9cfda48292",
    "paired_imprint": "3af2e1d880432854383c236dd0c6bf932aeb7d5176de32b7159584b3cb25cfea",
    "issuer": "50ceb167fca6acf31b8507124140ae4c7597b952ddd43103a5c7a62c173d0747",
}
EDITS = {"jpeg70", "jpeg25", "blur3", "erasing25", "noise001", "noise005",
         "resize05", "median7", "bright2"}
DEV = {"panel_appd", "panel_dct", "paired_dct", "failures_dct",
       "full_panel", "reprompt_challenge", "heldout"}
METHODS = ("base", "early", "amplitude", "late", "previous", "unconditional", "combined")


def load(name):
    data = (G / (name+".json")).read_bytes()
    if sha256(data).hexdigest() != PINS[name]:
        raise ValueError("Changed archive " + name)
    return json.loads(data)


def observations(folds):
    seen = {}
    for r in load("amplitude_archive")["rows"]:
        arm, i, c = r["arm"], r["i"], r["condition"]
        key = (arm, i, c)
        if key in seen:
            if any(r[k] != seen[key][k] for k in ("base", "profile", "rgb", "uid")):
                raise ValueError("Contradictory repeated source")
            continue
        seen[key] = r
        yield r["group"]+"_"+arm, "D"+str(i//16), r["uid"], c, r, "all"

    for name in ("heldout", "full_panel", "reprompt_challenge"):
        for item in load(name)["rows"]:
            m = item["identity"]
            fold = str(m["block"])
            if m.get("key", m.get("key_sha")) in folds[fold]["keys"]:
                raise ValueError("Key leakage")
            yield name, "C"+fold, m.get("uid", m.get("source")), m["condition"], item.get("row", item), fold

    for unit in load("draft_results8")["units"]:
        m = unit["id"]
        fold = str(m["slot"])
        if m["key"] in folds[fold]["keys"]:
            raise ValueError("Key leakage")
        for arm, data in unit["variants"].items():
            for c, r in data["rows"].items():
                yield "draft_"+arm, "C"+fold, m["uid"], c, dict(r, base=r["low"]), fold

    for item in load("issuer")["records"]:
        m = item["identity"]
        for c, r in item["rows"]["original"].items():
            yield "issuer", "G"+str(m["index"]), m["uid"], c, r, "all"
    for item in load("paired_imprint")["records"]:
        for c, pair in item["rows"].items():
            for side, r in pair.items():
                yield "paired_"+side, "G"+str(item["index"]), item["index"], c, r, "all"


def margins(profile, rules):
    z = np.asarray(profile)
    l = late.archived(z)
    early, path = rules["two_state"], rules["path"]
    e = np.r_[z[:, 5], z[:, 11]] @ early["w"] - early["cut"]
    h = (z[:, 16:21].ravel() - path["mean"]) / path["std"]
    a = np.log(z[2:6, 21]).mean() - path["target"] - h @ path["w"] - path["cut"]
    return float(e), float(a), l


def evaluate(folds):
    seen = set()
    for panel, key, uid, c, r, fold in observations(folds):
        identity = (panel, key, uid, c)
        if identity in seen or type(r["base"]) is not bool:
            raise ValueError("Invalid archived decision")
        seen.add(identity)
        out = dict(panel=panel, key=key, uid=uid, condition=c)
        if not r["base"]:
            yield dict(out, **dict.fromkeys(METHODS, False))
            continue
        e, a, l = margins(r["profile"], folds[fold]["rules"])
        prior = r.get("margins")
        if prior is not None and max(abs(e-prior["two_state"]), abs(a-prior["path"])) > 1e-7:
            raise ValueError("Published decision drift")
        accepted = late.accepts(True, e, a, l)
        yield dict(out, base=True, early=e >= 0, amplitude=a >= 0, late=l <= late.CUT,
                   previous=e >= 0 and a >= 0, unconditional=e >= 0 and a >= 0 and l <= late.CUT,
                   combined=accepted, early_margin=round(e, 12), path_margin=round(a, 12), late_score=l)


def endpoint(c):
    if c in EDITS:
        return "edits"
    if c.startswith("reprompt_"):
        return "reprompt"
    if c.startswith("pgd_"):
        return "pgd"
    return {"sibling_imprint_s150": "s150", "cross_imprint_s150": "cross"}.get(c, c)


def summarize(rows):
    table = {}
    for r in rows:
        panel, event = r["panel"], endpoint(r["condition"])
        counts = table.setdefault(panel, {}).setdefault(event, Counter())
        counts["n"] += 1
        for method in METHODS:
            counts[method] += int(r[method])
    return table


def result():
    rows = list(evaluate(load("amplitude_fit")["folds"]))
    selected = [r for r in rows if r["panel"] in DEV and r["base"]
                and endpoint(r["condition"]) in ("reprompt", "clean", "edits")]
    sensitivity = []
    regen = [r for r in rows if r["condition"] == "regen_s06" and r["base"]]
    for cutoff in (.05, .055, .06, .065, .07, .08, .10):
        for window in (0, .002, .003, .004, .006, 1):
            survive = [r for r in selected + regen if r["previous"] and
                       (r["path_margin"] > window or r["late_score"] <= cutoff)]
            sensitivity.append(dict(cut=cutoff, window=window,
                                    **Counter(endpoint(r["condition"]) for r in survive)))
    misses = [r for r in selected if endpoint(r["condition"]) == "reprompt" and r["combined"]]
    forged = [r for r in selected if endpoint(r["condition"]) == "reprompt"]
    good = [r for r in selected if endpoint(r["condition"]) in ("clean", "edits")]
    if not all(r["early"] for r in selected + regen):
        raise ValueError("Early check must be constant for this comparison")
    certificate = frontier.optimum(*map(frontier.quantize, (good, regen, forged)))
    sources = {k: len({(r["key"], r["uid"]) for r in forged if r[k]}) for k in METHODS}
    return dict(scope="exploratory", inputs=PINS, rule=sha256((HERE / "late.py").read_bytes()).hexdigest(),
                cutoff=late.CUT, window=late.PATH_WINDOW, linear=certificate, reprompt_sources=sources,
                strata=summarize(rows), development=summarize(
                    [dict(r, panel="selected") for r in selected])["selected"],
                sensitivity=sensitivity, misses=misses, records=rows)


if __name__ == "__main__":
    print(json.dumps(result(), ensure_ascii=False, allow_nan=False, indent=2))
