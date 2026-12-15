"""Finite-score certificates. No images, model, fitting, or test-set decision thresholds."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import json

HOME = Path(__file__).resolve().parent
EXP = HOME.parents[1]/"experiments"
I = EXP/"gateI_blind_20261214"
J = EXP/"gateJ_transfer_20261214"
NAMES = ("early","amplitude","late","V","semantic","snr","Q")
SIGNS = (1,1,-1,1,1,1,-1)


def check(cond,reason="certificate"):
    if not cond:
        raise ValueError(reason)


def load(p):
    return json.loads(p.read_bytes())


def name(t):
    return str(t["uid"])+"/"+t["condition"]


def rows():
    data = {}
    first = load(I/"measurements.json")["rows"]
    for x,y in zip(first,load(I/"results.json")["scores"],strict=True):
        check(name(x)==name(y))
        if x["panel"]=="test" and x["gate_h"]:
            data[name(x)] = dict(x,V=y["code_perpendicular"],Q=y["full_Q"],group="I")
    for r in load(J/"results.json")["rows"]:
        if r["base"] and r["H"]:
            check(name(r) not in data)
            data[name(r)] = dict(r,group="J")
    check(len(data)==50 and len({t["uid"] for t in data.values()})==14)
    return data


def exact_solve(a,b):
    matrix = [list(map(F,row))+[F(x)] for row,x in zip(a,b,strict=True)]
    n = len(matrix)
    check(all(len(r)==n+1 for r in matrix))
    for j in range(n):
        i = next(k for k in range(j,n) if matrix[k][j])
        matrix[i],matrix[j] = matrix[j],matrix[i]
        matrix[j] = [v/matrix[j][j] for v in matrix[j]]
        for k in range(n):
            if k!=j:
                matrix[k] = [x-matrix[k][j]*y for x,y in zip(matrix[k],matrix[j])]
    return [m[-1] for m in matrix]


def coordinates(data,k,fields=NAMES,decimal=False):
    def rat(x):
        return F(str(x)) if decimal else F(x)
    return [rat(data[k][f]) for f in fields]


def exact_weights(data,support,target,fields,decimal=False):
    columns = [coordinates(data,k,fields,decimal)+[1] for k in support]
    x = coordinates(data,target,fields,decimal)+[1]
    b = list(zip(*columns))
    w = exact_solve(b,x)
    check(min(w)>0 and all(sum(v*z for v,z in zip(row,w))==t for row,t in zip(b,x)),"Exact witness")
    return w


def choose(data,normals,target,fields):
    import numpy as np
    from scipy.optimize import linprog
    x = np.array([[data[k][f]-data[target][f] for f in fields] for k in normals])
    y = x/np.std(x,axis=0)
    eq = np.vstack([y.T,np.ones(len(x))])
    inputs = [0.]*len(fields)+[1.]
    r = linprog(np.zeros(len(x)),A_eq=eq,b_eq=inputs,method="highs")
    if not r.success:
        return None
    support = [k for k,v in zip(normals,r.x) if v>1e-10]
    w = exact_weights(data,support,target,fields)
    z = exact_weights(data,support,target,fields,decimal=True)
    return dict(target=target,fields=list(fields),support=support,binary=list(map(str,w)),decimal=list(map(str,z)),
                weights=list(map(float,w)))


def dominated(data,normal,forgery,fields):
    return all((data[normal][f]-data[forgery][f])*SIGNS[NAMES.index(f)]<=0 for f in fields)


def frontier(data,normals,attacks,fields):
    costs = {k:[n for n in normals if dominated(data,n,k,fields)] for k in attacks}
    table = []
    for size in range(len(attacks)+1):
        outcomes = []
        for sub in combinations(attacks,size):
            loss = {v for k in sub for v in costs[k]}
            outcomes.append((len(loss),len({data[k]["uid"] for k in loss})))
        table.append(dict(block_at_least=size,min_rows=min(x[0] for x in outcomes),
                          min_sources=min(x[1] for x in outcomes)))
    return dict(losses=costs,minimum=table)


def panels(data):
    for group in ("J","I+J"):
        normals = [k for k,v in data.items() if v["group"] in group and "reprompt" not in k]
        attacks = [k for k,v in data.items() if v["group"] in group and "reprompt" in k]
        yield group,normals,attacks


def compute():
    data = rows()
    target = "261596/reprompt_sd15"
    other = "261596/reprompt_sd21"
    witness = "477566/blur3"
    base = {"V":("V",),"H":NAMES[:3],"H_V":NAMES[:4],"all":NAMES}
    result = {}
    for group,normals,attacks in panels(data):
        result[group] = {k:frontier(data,normals,attacks,f) for k,f in base.items()}
        result[group]["box"] = {k:all(min(data[n][f] for n in normals)<=data[k][f]<=
                                     max(data[n][f] for n in normals) for f in NAMES) for k in attacks}
        fields = NAMES[:4] if group=="J" else NAMES
        cert = choose(data,normals,target,fields)
        check(cert is not None)
        result[group]["hull"] = cert
    check(dominated(data,witness,other,NAMES))
    result["witness"] = dict(normal=witness,attack=other,oriented_gap={
        f:s*(data[other][f]-data[witness][f]) for f,s in zip(NAMES,SIGNS)})
    result["hull_without_source"] = {}
    for uid in sorted({data[k]["uid"] for k in normals}):
        cert = choose(data,[k for k in normals if data[k]["uid"]!=uid],target,NAMES)
        if cert is not None:
            result["hull_without_source"][str(uid)] = cert
    return result


def verify(result):
    data = rows()
    for group,normals,attacks in panels(data):
        tab = result[group]
        for k,fields in [("V",("V",)),("H",NAMES[:3]),("H_V",NAMES[:4]),("all",NAMES)]:
            check(tab[k]==frontier(data,normals,attacks,fields))
        for attack in attacks:
            check(tab["box"][attack]==all(min(data[n][f] for n in normals)<=data[attack][f]<=
                                       max(data[n][f] for n in normals) for f in NAMES))
        for omit,cert in [("",tab["hull"])]+(list(result["hull_without_source"].items()) if group=="I+J" else []):
            check(cert["target"]=="261596/reprompt_sd15")
            check(cert["fields"]==list(NAMES[:4] if group=="J" else NAMES))
            check(all(k in normals and str(data[k]["uid"])!=omit for k in cert["support"]))
            for rep in ["binary","decimal"]:
                w = exact_weights(data,cert["support"],cert["target"],cert["fields"],rep=="decimal")
                check(cert[rep]==list(map(str,w)))
                if rep=="binary":
                    check(cert["weights"]==list(map(float,w)))
    w = result["witness"]
    check(w["normal"]=="477566/blur3" and w["attack"]=="261596/reprompt_sd21")
    check(w["oriented_gap"]=={f:s*(data[w["attack"]][f]-data[w["normal"]][f]) for f,s in zip(NAMES,SIGNS)})
    check(min(w["oriented_gap"].values())>0)


if __name__=="__main__":
    d = compute()
    verify(d)
    with (HOME/"certificate.json").open("x",encoding="utf8") as f:
        json.dump(d,f,indent=2,allow_nan=False)
    for key in ("J","I+J"):
        t = d[key]
        print(key,t["box"],list(zip(t["hull"]["support"],t["hull"]["weights"])))
        for k in ("V","H","H_V","all"):
            print(k,t[k]["minimum"])
    print("Verified source deletions",list(d["hull_without_source"]))
    print(d["witness"])
