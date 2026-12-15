"""Exact certificates for the quadratic design and the complete nonnegative ridge path.

No symbolic algebra package is needed. All input coordinates are treated as their exact
stored binary64 values. Integral kernel matrices eliminate standardization square roots.
"""
from math import lcm, gcd, factorial
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

import quadratic as q
from quadratic import check

HERE=Path(__file__).resolve().parent
PRIME=2147483647


def tr(a):
    return list(map(list,zip(*a,strict=True)))


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def product(a,b):
    t=tr(b)
    return [[dot(x,y) for y in t] for x in a]


def scaled(a):
    """Each column is multiplied by a power of two, then divided by its integer content."""
    out=[]
    for col in tr(a):
        pairs=[float(x).as_integer_ratio() for x in col]
        base=max(b for x,b in pairs)
        num=[x*(base//b) for x,b in pairs]
        g=gcd(*num) or 1
        out.append([x//g for x in num])
    return tr(out)


def pivots(a,prime=PRIME):
    """Return a set of linearly independent row indices and corresponding columns."""
    used=[]
    indices=[]
    matrix={}
    for idx,row in enumerate(a):
        b=[v%prime for v in row]
        for j in used:
            if b[j]:
                b=[(x-b[j]*y)%prime for x,y in zip(b,matrix[j],strict=True)]
        c=next((k for k,v in enumerate(b) if v),None)
        if c is not None:
            u=pow(b[c],-1,prime)
            matrix[c]=[x*u%prime for x in b]
            used.append(c)
            indices.append(idx)
    return indices,used


def rank_test(w,t,panels,fake):
    """Column changes from raw polynomials to centered ones are invertible over the reals."""
    a=[s+[v[i]*v[j] for i in range(8) for j in range(i,8)] for s,v in zip(w,t,strict=True)]
    train=panels["dev"]
    targets=panels["both"]&fake
    keep=panels["transfer"]&~fake
    out={}
    for key,m,cols in (("linear",train,w),("development",train,a),("add_three",train|targets,a),
                       ("preserve_new",train|targets|keep,a),("all",np.ones(len(train),bool),a)):
        ind=[i for i in range(len(m)) if m[i]]
        rows,which=pivots([cols[i] for i in ind])
        rank=len(rows)
        check(rank==min(len(ind),len(cols[0])),"Full rank not certified: "+key)
        out[key]=dict(rank=rank,rows=[ind[i] for i in rows],columns=which)
    return out


def divide(x,y):
    d,r=divmod(x,y)
    if r:
        raise ValueError("Not divisible")
    return d


def solve_int(a,b):
    """Fraction-free elimination on [A|B]. Return |det(A)| and |det(A)| A^-1 B."""
    n=len(a)
    m=len(b[0])
    cells=[x[:]+y[:] for x,y in zip(a,b,strict=True)]
    prev=1
    for i in range(n-1):
        if cells[i][i]==0:
            k=next(k for k in range(i+1,n) if cells[k][i])
            cells[i],cells[k]=cells[k],cells[i]
        p=cells[i][i]
        for k in range(i+1,n):
            v=cells[k][i]
            for j in range(i+1,n+m):
                cells[k][j]=divide(p*cells[k][j]-v*cells[i][j],prev)
        prev=p
    den=abs(cells[-1][n-1])
    check(den>0,"Singular input")
    out=[[0]*m for _ in range(n)]
    for i in range(n-1,-1,-1):
        for c in range(m):
            val=den*cells[i][n+c]-sum(cells[i][k]*out[k][c] for k in range(i+1,n))
            out[i][c]=divide(val,cells[i][i])
    return den,out


def affine(w,train):
    """Return denominator, numerators of W W_p^-1 and an integer basis of ker(W_D^T)."""
    wd=[w[i] for i in train]
    piv,_=pivots(wd)
    check(len(piv)==len(w[0]),"Linear rank")
    other=[j for j in range(len(train)) if j not in piv]
    den,numer=solve_int(tr([wd[i] for i in piv]),tr(w))
    L=tr(numer)
    z=[[0]*len(other) for _ in train]
    for k,j in enumerate(other):
        z[j][k]=den
        for m,i in enumerate(piv):
            z[i][k]=-L[train[j]][m]
    for k,row in enumerate(tr(z)):
        g=gcd(*row)
        for i in range(len(z)):
            z[i][k]//=g
    check(not any(any(row) for row in product(tr(wd),z)),"Null basis")
    return den,L,z,piv


def kernel(t,train,dev_zero,zero_denoms):
    """Compute K_ij=(z_i dot z_j)^2 and return it scaled by one common integer."""
    base=lcm(*zero_denoms)
    weights=[base//d for d in zero_denoms]
    check(sum(weights)==base,"Normal weights")
    shift=[]
    var=[]
    for col in tr(t):
        mu=dot([col[i] for i in dev_zero],weights)
        nums=[base*x-mu for x in col]
        v=divide(dot([nums[i]**2 for i in dev_zero],weights),base)
        check(v>0,"Degenerate coordinate")
        shift.append(nums)
        var.append(v)
    x=tr(shift)
    unit=lcm(*var)
    wy=[[a*(unit//b) for a,b in zip(x[j],var,strict=True)] for j in train]
    return unit**2,[[dot(row,v)**2 for v in wy] for row in x]


def interpolate(values):
    """Return coefficients in ascending order times degree factorial from f(0), ..., f(r)."""
    r=len(values)-1
    coeff=[0]*(r+1)
    poly=[1]
    dif=values[:]
    for j in range(r+1):
        v=dif[0]*(factorial(r)//factorial(j))
        for a,b in enumerate(poly):
            coeff[a]+=v*b
        dif=[u-v for u,v in zip(dif[1:],dif)]
        poly=[u-j*v for u,v in zip([0]+poly,poly+[0],strict=True)]
    return coeff


def polynomial(w,t,train,zero,zero_denoms,invweight,y):
    """All score numerators share a strictly positive degree-r denominator on [0,infinity]."""
    den,L,Z,piv=affine(w,train)
    r=len(Z[0])
    unit,K=kernel(t,train,zero,zero_denoms)
    M=product(K,Z)
    A=[[d*x for x in row] for row,d in zip(Z,invweight,strict=True)]
    H=product(tr(Z),[M[i] for i in train])
    T=product(tr(Z),A)
    b=product(tr(Z),[[v] for v in y])
    base=[dot(l,[y[j] for j in piv]) for l in L]
    share=product(L,[M[train[j]] for j in piv])
    N=[[den*v-u for v,u in zip(a,h,strict=True)] for a,h in zip(M,share,strict=True)]
    E=product(L,[A[j] for j in piv])
    values=[]
    for lam in range(r+1):
        s=unit*lam
        mat=[[v+s*u for v,u in zip(a,h,strict=True)] for a,h in zip(H,T,strict=True)]
        det,sol=solve_int(mat,b)
        v=tr(sol)[0]
        check([dot(row,v) for row in mat]==[det*x[0] for x in b],"Solve")
        pred=[det*l+dot(n,v)-s*dot(e,v) for l,n,e in zip(base,N,E,strict=True)]
        d=det*den
        check(all(pred[i]==d*y[j] for j,i in enumerate(train)) if lam==0 else True,"Interpolation")
        values.append([d]+pred)
    polys=[interpolate(v) for v in tr(values)]
    check(all(x>0 for x in polys[0]),"Positive determinant")
    return polys

def evaluate_poly(p,a,b):
    """Numerator of p(a/b), degree padded to len(p)-1. Endpoint b=0 gives leading coefficient."""
    v=p[-1]
    c=1
    for x in p[-2::-1]:
        c*=b
        v=v*a+c*x
    return v


def obtain(rows,uid,panels,fake,key,frame):
    w=scaled([[1,*row["old"],*row[frame][key]] for row in rows])
    t=[row[5:] for row in w]
    train=np.flatnonzero(panels["dev"]).tolist()
    good=panels["dev"]&~fake
    zero=np.flatnonzero(good).tolist()
    zd=q.class_denoms(uid,good).tolist()
    inv=[int(round(1/v)) for v in q.balance(uid,fake,panels["dev"])[train]]
    y=[int(fake[i]) for i in train]
    rank=rank_test(w,t,panels,fake)
    return rank,polynomial(w,t,train,zero,zd,inv,y)


def match(polys,obs):
    worst={}
    for label,z in (("minimum",(0,1)),("ridge",float(obs["fit"]["ridge_scale"]).as_integer_ratio()),("linear",(1,0))):
        a,b=z
        d=evaluate_poly(polys[0],a,b)
        pred=[evaluate_poly(p,a,b)/d for p in polys[1:]]
        true=[r[label][0] for r in obs["rows"]]
        err=max(abs(u-v) for u,v in zip(pred,true,strict=True))
        check(err<1.e-8,"Path disagreement "+label)
        worst[label]=err
    return worst


def split(c):
    """Positive simultaneous scaling avoids fractions in de Casteljau subdivision."""
    degree=len(c)-1
    left=[]
    right=[]
    for j in range(degree+1):
        left.append(c[0]<<(degree-j))
        right.append(c[-1]<<(degree-j))
        c=[a+b for a,b in zip(c,c[1:])]
    return left,right[::-1]


def bern(p):
    # After x=lambda/(1+lambda), multiply p by (1-x)^degree and degree factorial.
    d=len(p)-1
    return [c*factorial(j)*factorial(d-j) for j,c in enumerate(p)]


def solve_loss(polys,normal,targets):
    """Give a matching lower bound and witness for the least loss when all targets are vetoed."""
    assert normal and targets
    which=normal+targets
    root={i:bern(polys[i+1]) for i in which}
    best=len(normal)+1
    witness=None
    cover=[]
    todo=[(0,0,root)]
    n=0
    while todo:
        depth,k,v=todo.pop()
        n+=1
        check(depth<=80 and n<=100000,"Inconclusive cover")
        for pos,idx in [(0,k),(-1,k+1)]:
            f=min(v[i][pos] for i in targets)
            loss=sum(v[i][pos]>=f for i in normal)
            if loss<best:
                best=loss
                witness=(idx,2**depth-idx)
        forced=[]
        for i in normal:
            for j in targets:
                if all(a>=b for a,b in zip(v[i],v[j],strict=True)):
                    forced.append([i,j])
                    break
        if len(forced)>=best:
            cover.append(dict(depth=depth,k=k,forced=forced))
        else:
            both={i:split(v[i]) for i in which}
            todo.extend((depth+1,2*k+child,{i:w[child] for i,w in both.items()}) for child in (1,0))
    a,b=witness
    g=gcd(a,b)
    a//=g;b//=g
    exact={i:evaluate_poly(polys[i+1],a,b) for i in which}
    d=evaluate_poly(polys[0],a,b)
    f=min(exact[i] for i in targets)
    lost=[i for i in normal if exact[i]>=f]
    safe=[exact[i] for i in normal if exact[i]<f]
    check(len(lost)==best and all(len(z["forced"])>=best for z in cover),"Attainment")
    check(sum(Fraction(1,2**z["depth"]) for z in cover)==1,"Cover")
    finite=[a,b]
    if b==0:
        # Strictly retained normals allow a finite witness by continuity.
        for power in range(101):
            s=2**power
            values={i:evaluate_poly(polys[i+1],s,1) for i in which}
            cutoff=min(values[i] for i in targets)
            if sum(values[i]>=cutoff for i in normal)==best:
                finite=[s,1]
                break
        check(finite[1]!=0,"Finite witness not found")
    return dict(minimum=best,lambda_pair=[a,b],finite=finite,lost_indices=lost,lowest_forgery=f/d,
                largest_retained=max(safe)/d if safe else None,cover=cover)


def fixed_obstruction(polys,normal,targets,cal):
    """If there is no obstruction, give an exact endpoint with zero errors."""
    all_ids=normal+targets+cal
    root={i:bern(polys[i+1]) for i in all_ids}
    todo=[(0,0,root)]
    cover=[]
    while todo:
        depth,k,v=todo.pop()
        check(depth<=80 and len(cover)<100000,"Calibration cover")
        for pos,idx in [(0,k),(-1,k+1)]:
            cut=max(v[i][pos] for i in cal)
            if max(v[i][pos] for i in normal)<=cut<min(v[i][pos] for i in targets):
                return dict(feasible=True,lambda_pair=[idx,2**depth-idx])
        pair=next(([i,j] for i in normal+cal for j in targets
                   if all(a>=b for a,b in zip(v[i],v[j],strict=True))),None)
        extra=next((i for i in normal if all(all(a>b for a,b in zip(v[i],v[j],strict=True))
                                             for j in cal)),None) if pair is None else None
        if pair is not None or extra is not None:
            cover.append(dict(depth=depth,k=k,pair=pair,strict_loss=extra))
        else:
            both={i:split(v[i]) for i in all_ids}
            todo.extend((depth+1,2*k+child,{i:w[child] for i,w in both.items()}) for child in (1,0))
    return dict(feasible=False,cover=cover)


def certificate(data,obs,key,frame):
    rows,uid,panels,fake=data
    rank,polys=obtain(*data,key,frame)
    worst=match(polys,obs)
    parts={}
    for label in ("test","transfer","both"):
        normal=np.flatnonzero(panels[label]&~fake).tolist()
        targets=np.flatnonzero(panels[label]&fake).tolist()
        result=solve_loss(polys,normal,targets)
        if result["minimum"]==0:
            cal=np.flatnonzero(panels["dev"]&~fake).tolist()
            result["development_cut"]=fixed_obstruction(polys,normal,targets,cal)
        parts[label]=result
    digest=sha256()
    for poly in polys:
        for v in poly:
            digest.update(hex(v).encode()+b"\n")
    # Normalize once in the integer domain for display. Bounds use the full integers.
    scale=sum(polys[0])
    display=[[value/scale for value in polynomial] for polynomial in polys]
    check(all(x>0 for x in display[0]),"Display denominator")
    return dict(rank=rank,agreement=worst,polynomial_sha256=digest.hexdigest(),panels=parts,display=display)


def compute(data=None):
    data=q.inputs() if data is None else data
    obs=json.loads((HERE/"quadratic.json").read_bytes())
    out={}
    for key in q.SETTINGS:
        out[key]={}
        for frame in q.PATHS:
            cert=certificate(data,obs["results"][key][frame],key,frame)
            out[key][frame]=cert
            print(key,frame,{k:(p["minimum"],p["lambda_pair"],len(p["cover"]),
                                  p.get("development_cut",{}).get("feasible")) for k,p in cert["panels"].items()},
                  flush=True)
    return dict(prime=PRIME,rows=[dict(panel=r["panel"],uid=r["uid"],condition=r["condition"])
                for r in data[0]],paths=out)


if __name__=="__main__":
    result=compute()
    with (HERE/"ridge.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,allow_nan=False,separators=(",",":"))
