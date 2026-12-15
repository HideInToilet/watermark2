"""Build a portable, self-contained threshold explorer from the checked matched-path summary."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
import json,sys
HOME=Path(__file__).resolve().parent
P=HOME.parents[1]/"experiments"/"gateP_matched_20261215"
R=P.parent/"gateR_regen_20261215"


def dct_panel():
    """Re-express the source-standardized sum in raw coordinates for the display."""
    d=json.loads((R/"results.json").read_bytes())
    rows=[dict(u=x["uid"],c=x["condition"],s=x["panel"],l=x["late"],q=x["quadratic"])
          for x in d["rows"] if x["panel"]=="dev" or x["window"]]
    dev=[x for x in rows if x["s"]=="dev"]
    n=Counter(x["u"] for x in dev)
    weights=[1/(len(n)*n[x["u"]]) for x in dev]
    def sd(key):
        mean=sum(a*x[key] for a,x in zip(weights,dev))
        return sum(a*(x[key]-mean)**2 for a,x in zip(weights,dev))**.5
    w=sd("q")/(sd("q")+sd("l"))
    cut=max(x["l"]*w+x["q"]*(1-w) for x in dev)
    test=[x for x in d["rows"] if x["panel"]!="dev"]
    assert (len(dev),len(rows),len(test))==(22,37,132)
    for r in test:
        accept=r["pred"]["early_amplitude"] and (not r["window"] or
                  r["late"]*w+r["quadratic"]*(1-w)<=cut)
        assert accept==r["pred"]["sum"]
        if not r["window"]:
            assert accept==("reprompt" not in r["condition"])
    counts=Counter("fake" if "reprompt" in x["condition"] else "regen"
                   if x["condition"]=="regen_s06" else "normal" for x in test)
    a=d["frontier"]["actual"]["both"]
    return dict(rows=rows,w=w,counts=counts,example=float(Fraction(a["mid"])),
                edges=[float(Fraction(a[k])) for k in ("lo","hi")],
                fixed=d["fixed"],linear=d["frontier"]["random_linear"][0])


def build():
    d=json.loads((P/"results.json").read_bytes())
    paths={name:{k:dict(cut=v["cut"],random=[v[g]["random_success"] for g in ("test","transfer","both")])
                 for k,v in path["methods"].items()} for name,path in d["paths"].items()}
    rows=[dict(u=r["uid"],c=r["condition"],s=r["panel"],
            **{key:{f:r[key][f] for f in ("H","amplitude","V4","V3","Q4","Q3")} for key in paths})
          for r in d["rows"] if r["panel"]!="dev"]
    assert len(rows)==53
    axis=json.loads((HOME/"axis.json").read_bytes())
    minimum={p:[axis[p]["exact_binary_inputs"][g]["min_loss"] for g in ("transfer","both")] for p in paths}
    proof=json.loads((HOME/"span.json").read_bytes())
    constrained={p:[proof[p]["proof"]["exact_binary_inputs"]["panels"][g]["minimum"] for g in ("transfer","both")] for p in paths}
    data=json.dumps(dict(paths=paths,rows=rows,minimum=minimum,constrained=constrained,dct=dct_panel()),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    page=(HOME/"explore.html.in").read_text(encoding="utf8")
    for key,file in (("PANEL","dct.html.in"),("CODE","dct.js.in"),("STYLE","dct.css.in")):
        page=page.replace("__DCT_"+key+"__",(HOME/file).read_text(encoding="utf8"))
    return page.replace("__WATERMARK_DATA__",data)


if __name__=="__main__":
    dst=Path(sys.argv[1])
    dst.write_text(build(),encoding="utf8",newline="\n")
    print(dst,dst.stat().st_size)
