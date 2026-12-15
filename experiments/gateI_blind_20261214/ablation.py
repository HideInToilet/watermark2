"""Low-tail diagnostics. Fixed raw coordinate masks do not change Gram-Schmidt order."""
import json
from pathlib import Path
import sys
import numpy as np
import analysis as a
import sensitivity as s


def fit(study, x, block=None):
    keep = study.fit.copy()
    if block is not None:
        keep &= study.block!=block
    n,f = keep & ~study.f, keep & study.f
    w = a.weights(study.ids,n)
    mu = w @ x
    sd = np.maximum(np.sqrt(w @ ((x-mu)**2)),1e-8)
    z = (x-mu)/sd
    u = a.weights(study.ids,f) @ z
    u /= np.linalg.norm(u)
    v = np.sum((z-(z @ u)[:,None]*u)**2,axis=1)
    low = v[n].min()
    return n,mu,sd,z,u,v,low


def inspect(study, x):
    n,mu,sd,z,u,v,low = fit(study,x)
    losses = (v[study.n]<low).sum()
    return dict(target=v[study.t].item(),cut=float(low),normal_min=float(v[study.n].min()),
                losses=int(losses),repair=bool(v[study.t].item()<low),
                rank=int((v[study.n]>v[study.t].item()).sum()))


def analyze(raw):
    st = a.Study(a.validate(raw))
    x = st.array("code")[:,0,:]
    seed = 202612143
    rng = np.random.Generator(np.random.PCG64(seed))
    axes = rng.standard_normal((8192,8))
    axes /= np.linalg.norm(axes,axis=1)[:,None]
    success, test_holds = [], []
    for b in (None,0,1,2,3):
        normal,mu,sd,z,u,v,low = fit(st,x,b)
        r = np.sum(z*z,axis=1)[:,None]-(z @ axes.T)**2
        cuts = r[normal].min(axis=0)
        success.append((r[st.t][0]<cuts) & (r[st.n].min(axis=0)>=cuts))
        if b is None:
            data = dict(cut=float(low),mean=mu.tolist(),rms=sd.tolist(),axis=u.tolist(),
                        axis_tail=int((r[st.t][0]<=v[st.t].item()).sum()),
                        target_z=z[st.t][0].tolist(),q=float((z[st.t]**2).sum()),
                        along=(z @ u)[st.t].item(),v=v[st.t].item())
        else:
            for j in np.flatnonzero(st.dev & (st.block==b)):
                row = st.rows[j]
                test_holds.append(dict(uid=row["uid"],condition=row["condition"],key_block=b,
                                    v=float(v[j]),cut=float(low),reject=bool(v[j]<low)))
    data["random_axis"] = dict(seed=seed,n=len(axes),success=[int(hit.sum()) for hit in success],
                                stable=int(np.logical_and.reduce(success).sum()))
    data["held_development"] = test_holds
    data["branch"] = {k:inspect(st,st.array(k)[:,0,:]) for k in ("full","mid","code","endpoint","geometry")}
    data["drop_coordinates"] = {str(t):inspect(st,np.delete(x,[j,j+4],axis=1))
                                for j,t in enumerate((37,10,22,47))}
    data["band_only"] = {label:inspect(st,x[:,start:start+4]) for start,label in ((0,"40-56"),(4,"56-72"))}
    return data


if __name__=="__main__":
    d = analyze(a.verified(Path(sys.argv[1]),s.RAW))
    with Path(sys.argv[2]).open("x") as f:
        json.dump(d,f,indent=2)
    print([r for r in d.pop("held_development") if r["reject"]])
    print(d)
