"""Key-deletion and development holdout checks for the two exploratory low tails."""
import json
from pathlib import Path
import numpy as np
import analysis as a
import sensitivity as s

ROOT = Path(__file__).resolve().parent


def check(study, x):
    folds = [list(s.batches(study,x,omit=k)) for k in (None,0,1,2,3)]
    summary, all_pass = {}, []
    for group in zip(*folds):
        label = group[0][0]
        for low in (True, False):
            name = label+("_low" if low else "_high")
            correct, held_loss, keys, hold_hits = [], [], [], []
            for b,(_,v,lo,hi) in enumerate(group):
                deny = v<lo if low else v>hi
                correct.append(deny[study.t][0] & ~deny[study.n].any(axis=0))
                if b:
                    held = study.dev & (study.block==b-1)
                    held_loss.append(deny[held & ~study.f].sum(axis=0))
                    keys.append(deny[held & ~study.f].any(axis=0))
                    hold_hits.append(deny[held & study.f].sum(axis=0))
            stable = np.logical_and.reduce(correct)
            all_pass.append((low,stable))
            summary[name] = dict(stable=int(stable.sum()),
                     stable_each=[int(c.sum()) for c in correct],
                     held_normal_loss=np.sum(held_loss,axis=0).tolist() if x.shape[1]==1 else None,
                     held_keys_lost=np.sum(keys,axis=0).tolist() if x.shape[1]==1 else None,
                     held_forged_rejections=np.sum(hold_hits,axis=0).tolist() if x.shape[1]==1 else None)
    summary["either_low_stable"] = int(np.logical_or.reduce([v for k,v in all_pass if k]).sum())
    summary["either_side_stable"] = int(np.logical_or.reduce([v for k,v in all_pass]).sum())
    return summary


def evaluate(raw,controls):
    st = a.Study(a.validate(raw))
    r = np.asarray([t["random"] for t in controls["rows"][:56]])
    return dict(coded=check(st,st.array("code")),random=check(st,r))


if __name__=="__main__":
    import sys
    result = evaluate(a.verified(Path(sys.argv[1]),s.RAW), a.verified(Path(sys.argv[2]),sys.argv[3]))
    with Path(sys.argv[4]).open("x") as f:
        json.dump(result,f,indent=2)
    print(result)
