"""Post hoc score separation and sensitivity to omitting one development key."""
from pathlib import Path
import json
import draft_balance_audit as audit
from draft_balance_audit import f,d,p,b,load,HERE,digest,check

BALANCE = "58e326a13da5ad8daab4def8841ad4f3723a1312f9d3501f5cfe8d3b2e2b7b39"
READ = "8571ff78f8d569ed4a9fac3fb9ae755b12bf8ec416d45b7bd16425f432d388f9"
LOW = d.ra.TH


def records():
    dev = load(HERE/"draft_results8.json",f.audit.rd.PRIOR)
    read = load(HERE/"draft_read.json",READ)
    fresh = load(HERE/"draft_four.json",b.PRIOR)
    balance = load(HERE/"draft_balance.json",BALANCE)
    check(f.audit.summarize(dev,read["entries"])==read["summary"],"Old observations")
    check(audit.summarize(fresh,balance["units"])==balance["summary"],"New observations")
    out = {}
    for method in ("full","projected","band"):
        arm,mode = audit.a.METHODS[method]
        def rows(unit,old):
            uid = unit["id"]["uid"]
            entry = {}
            for c in p.CONDS:
                if old:
                    r = unit["variants"][arm]["rows"][c]
                    score = read["entries"][f"{uid}_{c}"]["band"]["score"] if mode=="band" else r["score"]
                else:
                    r = unit["arms"][arm][c]["row"]
                    score = r[mode]["score"]
                entry[c] = None if r["pc"] else score
            return dict(slot=unit["id"]["slot"],uid=uid,scores=entry)
        out[method] = ([rows(u,True) for u in dev["units"]],[rows(u,False) for u in fresh["units"]])
    return out


def floor(training):
    """Tightest inclusive cutoff preserving all originally accepted benign decisions."""
    return min(u["scores"][c] for u in training for c in p.CONDS[:4]
               if u["scores"][c] is not None and u["scores"][c]>=LOW)


def count(data,t):
    def total(cs):
        return sum(u["scores"][c] is not None and u["scores"][c]>=t for u in data for c in cs)
    return dict(clean=total(p.CONDS[:1]),edits=total(p.CONDS[1:4]),reprompt=total(p.CONDS[4:]))


def report(data):
    out = {}
    for method,(dev,fresh) in data.items():
        paired = []
        for slot in range(4):
            keep = [u for u in dev if u["slot"]!=slot]
            test = [u for u in dev if u["slot"]==slot]
            check(len(keep)==6 and len(test)==2,"Key split")
            threshold = floor(keep)
            paired.append(dict(omit=slot,cut=threshold,test=count(test,threshold),fresh=count(fresh,threshold)))
        cross = {k:sum(r["test"][k] for r in paired) for k in paired[0]["test"]}
        cut = floor(dev)
        out[method] = dict(cut=cut,development=count(dev,cut),fresh=count(fresh,cut),cross=cross,folds=paired)
        for k,batch in (("dev_range",dev),("fresh_range",fresh)):
            peak = max(u["scores"][c] for u in batch for c in p.CONDS[4:] if u["scores"][c] is not None)
            limit = floor(batch)
            out[method][k] = dict(peak=peak,limit=limit,gap=limit-peak)
    return dict(script=digest(Path(__file__)),development=READ,fresh=b.PRIOR,analysis=out)


if __name__=="__main__":
    result = report(records())
    dest = HERE/"draft_floor.json"
    if dest.exists():
        check(json.loads(dest.read_bytes())==result,"Changed analysis")
    else:
        with dest.open("x",encoding="utf-8",newline="\n") as fp:
            json.dump(result,fp,indent=2,allow_nan=False)
    print(digest(dest))
    for name,table in result["analysis"].items():
        print(name,table)
