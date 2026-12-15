"""Weighted second moments in the complement of the stored trajectory Gram matrix."""
import numpy as np


def weighted_scale(basis,w):
    """Return q, the mean contrast, and the null variance of its diagonal form."""
    b = np.asarray(basis,float)
    w = np.asarray(w,float)
    if b.ndim!=2 or w.ndim!=1 or b.shape[1]!=len(w) or not np.isfinite(w).all():
        raise ValueError("Inconsistent dimensions")
    q = len(w)-len(b)
    if q<=4:
        raise ValueError("Insufficient dimension")
    h = np.sum(b**2,axis=0)
    s = (1.-h) @ w
    t = (1.-2*h) @ (w*w)+np.sum(((b*w) @ b.T)**2)-s*s/q
    v = 2*t/(q*(q+2))
    if v<=1e-24 or not np.isfinite(v):
        raise ValueError("Zero contrast")
    return q,s/q,v


def forms(d,b,w):
    """d has shape frames by rows by width. Return diagonal then sqrt(2) off-diagonal."""
    q,mean,v = weighted_scale(b,w)
    r = d.shape[1]
    vals = (d*w) @ d.transpose(0,2,1)
    tr = np.diagonal(vals,axis1=1,axis2=2)-mean
    head = tr.mean(axis=1,keepdims=True)
    common = np.sqrt((q-1)/(q*v))
    diag = (tr-head)*common+head*np.sqrt((q-1)/((q-r)*v))
    i,j = np.triu_indices(r,1)
    return np.concatenate([diag,vals[:,i,j]*(np.sqrt(2.)*common)],axis=1)


def project(raw,b):
    """Batched reorthogonalization with the same source of randomness across images."""
    n,r,w = raw.shape
    t = raw.reshape(-1,w)
    t = t-(t @ b.T) @ b
    t -= (t @ b.T) @ b
    t = t.reshape(n,r,w)
    for i in range(r):
        x = t[:,i]
        for _ in range(2):
            for j in range(i):
                y = t[:,j]
                x -= np.einsum("ij,ij->i",x,y)[:,None]*y
        u = np.linalg.norm(x,axis=1)
        if np.min(u)<1e-6 or not np.isfinite(u).all():
            raise ValueError("Unstable frame")
        x /= u[:,None]
    return t


def bank(n,seed,reps=512):
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.standard_normal((reps,4,n))


def one(path,parts,g,raw,endpoint):
    full,mid,code = parts
    steps = dict(zip(g.TIMES,path,strict=True))
    old = np.vstack([*[steps[t] for t in g.OLD], mid, code, full-mid-code])
    b,ratio = g.history(old)
    d,lengths,err = g.frame(np.stack([steps[t] for t in g.NEW]),b)
    w = 2.*mid*code
    q,mean,v = weighted_scale(b,w)
    z = forms(d[None,:,:],b,w)
    keyless = forms(d[None,:,:],b,steps[50]**2) if endpoint else None
    null = []
    # Bound working memory while keeping the same Gaussian stream.
    for start in range(0,len(raw),32):
        random = project(raw[start:start+32],b)
        err = max(err,float(np.max(np.abs(random @ b.T))),
                     float(np.max(np.abs(random @ random.transpose(0,2,1)-np.eye(4)))))
        null.append(forms(random,b,w))
    if err>1e-8:
        raise ValueError("Loss of orthogonality")
    all_x = np.vstack([z,*null])
    if not np.isfinite(all_x).all():
        raise ValueError("Nonfinite form")
    return all_x,keyless,dict(q=q,ratio=ratio,min_length=float(lengths.min()),error=err,mean=mean,v=v)
