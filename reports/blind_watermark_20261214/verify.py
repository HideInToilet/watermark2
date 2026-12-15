"""Offline replay. Runs no model and requires no GPU, secrets, or image files."""
from pathlib import Path
from hashlib import sha256
import os
import math
import json
import subprocess
import sys
os.environ.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
import numpy as np
import evidence

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
EXP=BASE/"experiments"
PATHS=dict(zip("IJKLMNOPQR",[EXP/d for d in (
    "gateI_blind_20261214","gateJ_transfer_20261214","gateK_archive_20261214","gateL_field_20261214",
    "gateM_slots_20261214","gateN_local_20261215","gateO_precision_20261215","gateP_matched_20261215","gateQ_coupling_20261215",
    "gateR_regen_20261215")]))
I=PATHS["I"]


def load(base,k="results"):
    return json.loads((base/(k+".json")).read_bytes())


def compare(x,y,label):
    if isinstance(y,dict):
        if not isinstance(x,dict) or x.keys()!=y.keys():
            raise ValueError(label+" keys")
        for k,v in y.items():
            compare(x[k],v,label+"."+k)
    elif isinstance(y,list):
        if len(x)!=len(y):
            raise ValueError(label+" length")
        for j,(a,b) in enumerate(zip(x,y)):
            compare(a,b,label+"["+str(j)+"]")
    elif isinstance(y,float):
        if not math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-9):
            raise ValueError((label,x,y))
    elif x!=y:
        raise ValueError((label,x,y))


def verify_group(name):
    d=PATHS.get(name,HERE)
    sys.path.insert(0,str(d))
    if name=="I":
        import analysis as a
        import sensitivity,stability,ablation
        input_hash="fea525d5ac88877720afe846259ae14d38e7018444049c3dde555b57706b272b"
        bank_hash="616a9f5479dfc45b8b05875c88ac4369da29587cc81f4b0e991248aa1ff159de"
        raw=a.verified(I/"measurements.json",input_hash)
        controls=a.verified(I/"controls.json",bank_hash)
        compare(dict(a.analyze(raw),measurements_sha256=input_hash),load(I),"I")
        compare(dict(sensitivity.compute(raw,controls),controls_sha256=bank_hash),load(I,"sensitivity"),"I.sensitivity")
        compare(stability.evaluate(raw,controls),load(I,"stability"),"I.stability")
        compare(ablation.analyze(raw),load(I,"ablation"),"I.ablation")
    elif name=="J":
        import evaluate as e
        t=e.evaluate(d,"3464c6ad67527ab4a43b57c24a032f560aea21a8e9fba0c0e342e190befb00f7",
                     "369bd0b3871a4f567e6e010a0b8a50761844f71426ef5b52b29a2c2afc34671a",I)
        compare(t,load(d),"J")
    elif name=="K":
        import evaluate as e
        compare({k:e.evaluate(k) for k in ("full_panel","reprompt_challenge")},load(d),"K")
    elif name=="L":
        import evaluate as e
        result=e.evaluate([load(d,g) for g in e.GROUPS])
        result["sha256"]={g:sha256((d/(g+".json")).read_bytes()).hexdigest() for g in e.GROUPS}
        compare(result,load(d),"L")
    elif name=="M":
        import moments as m
        import robustness
        compare(dict(dct=m.dct(load(d,"dev"),load(d,"test")),full=m.full()),load(d),"M")
        compare(robustness.evaluate(),load(d,"robustness"),"M.utility")
    elif name=="N":
        import evaluate as e
        import contrast
        compare(e.replay(),load(d),"N")
        compare(contrast.summary([load(d,g) for g in e.GROUPS]),load(d,"contrast"),"N.contrast")
    elif name=="O":
        import evaluate as e
        compare(e.evaluate(),load(d),"O")
    elif name=="P":
        import evaluate as e
        compare(e.evaluate(e.collect()),load(d),"P")
    elif name=="Q":
        import coupled
        compare(coupled.compute(),load(d),"Q")
    elif name=="R":
        import utility
        import influence
        compare(utility.evaluate(),load(d),"R")
        compare(influence.evaluate(),load(d,"sensitivity"),"R.influence")
    elif name=="bounds":
        import certificate
        certificate.verify(load(HERE,"certificate"))
    elif name=="axes":
        import axis,subspace,span
        rows=axis.matched.collect()
        compare(axis.compute(rows),load(HERE,"axis"),"axis")
        compare(subspace.compute(rows),load(HERE,"subspace"),"subspace")
        compare(span.compute(rows),load(HERE,"span"),"span")
    elif name=="quadratic":
        import quadratic,ridge,ridge_controls
        source=quadratic.inputs()
        compare(quadratic.compute(source),load(HERE,"quadratic"),"quadratic")
        compare(ridge.compute(source),load(HERE,"ridge"),"ridge")
        compare(ridge_controls.compute(source),load(HERE,"ridge_controls"),"ridge_controls")
    elif name=="summary":
        import tables
        tables.check()
    else:
        raise ValueError(name)
    print("PASS",name,flush=True)


def main():
    if len(sys.argv)>1:
        verify_group(sys.argv[1])
        return
    pins=load(HERE,"sha256")
    for path,h in pins.items():
        p=BASE/path
        if not p.resolve().is_relative_to(BASE) or sha256(p.read_bytes()).hexdigest()!=h:
            raise ValueError(path)
    print("PASS",len(pins),"file digests",flush=True)
    print("PASS",evidence.ensure_raw(),"decompressed arrays",flush=True)
    for name in (*PATHS,"bounds","axes","quadratic","summary"):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),name],cwd=BASE,check=True)
    for tag in ("I","J","M","N","P","Q","R"):
        directory=PATHS[tag]/"tests"
        if directory.is_dir():
            subprocess.run([sys.executable,"-m","unittest","discover","-s",str(directory),"-q"],cwd=BASE,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s",str(HERE/"tests"),"-q"],cwd=BASE,check=True)
    print("Verified all offline summaries.",flush=True)


if __name__=="__main__":
    main()
