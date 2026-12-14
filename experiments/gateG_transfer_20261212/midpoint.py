"""Post hoc single-threshold control using only SD 2.1 source scores to set its value."""
from pathlib import Path
import benign_fit as b
from freeze import load, HERE, F, digest, check
import xl_next as xl

SD = "71cbef19a2b20b464cc73134119337f856664cf13137d5f0903f214d1c167178"
NEXT = "5fac53a6df1298d0d1ca470a83435c7c8ae13d54a99c027976d4867146f74fd5"


def inputs():
    for r in load(HERE/"rescue.json",SD)["rows"]:
        d = r["decision"]
        yield r["set"],r["condition"],r["base"],d["frozen"],d["combined"]
    for r in load(HERE/"xl_transfer.json",b.paired.ARCHIVE)["rows"]:
        m = r["identity"]
        if m["arm"]==xl.ARM:
            d = xl.decide(r["base"],r["profile"])
            yield "XL1",m["condition"],r["base"],d["frozen"],d["combined"]
    for r in load(HERE/"xl_next.json",NEXT)["rows"]:
        d = r["decision"]
        yield "XL2",r["identity"]["condition"],r["base"],d["frozen"],d["combined"]


def compare(t):
    result = {}
    for name,c,base,score,combo in inputs():
        g = "edits" if c in b.EDITS and not name.startswith("XL") else c
        row = result.setdefault(name,{}).setdefault(g,dict(n=0,base=0,midpoint=0,combined=0,discordant=0))
        pred = base and score is not None and score>=t
        row["n"] += 1
        row["base"] += int(base)
        row["midpoint"] += int(pred)
        row["combined"] += int(combo)
        row["discordant"] += int(pred!=combo)
    return result


def main():
    import run
    arch = load(F/"results.json",b.MANIFEST)
    scores = []
    for j in range(5):
        file = f"C_{j}_sibling_imprint_s150.json"
        part = load(F/arch["probe_sha"][:16]/file,arch["files"][file])
        check(len(part["rows"])==8,"Incomplete source")
        scores.extend(float(b.vec(r)@b.ts.WEIGHTS) if r["eligible"] else None for r in part["rows"])
    top = max(v for v in scores if v is not None)
    check(top<b.ts.CUTOFF,"No gap")
    t = (top+b.ts.CUTOFF)/2
    out = dict(code=digest(Path(__file__)),manifest=b.MANIFEST,source_scores=scores,
               clean_min=b.ts.CUTOFF,cutoff=t,results=compare(t))
    run.publish(HERE/"midpoint.json",out)
    print(t,sum(v["discordant"] for group in out["results"].values() for v in group.values()))


if __name__=="__main__":
    main()
