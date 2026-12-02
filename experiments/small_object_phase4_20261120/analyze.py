"""Calibrate on independent scenes, select on Pilot, then score a frozen confirmation."""
import csv
import gzip
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
BASE='224/g8/k4/plain'
LEGAL=('jpeg','blur8','noise','crop','resize')
SCALES=((224,),(336,),(448,),(224,448),(336,448),(224,336,448))


def name(scales,g,k,aug):
    return f'{"+".join(map(str,scales))}/g{g}/k{k}/'+('aug' if aug else 'plain')


def scores(f,keep):
    conditions=f['conditions'].tolist()
    out={'RGB':f['rgb']}
    for g in (8,16,32):
        for scales in SCALES:
            if keep and not any(name(scales,g,k,a) in keep for k in (1,4,8) for a in (False,True)):
                continue
            maps=np.mean([f[f's{s}g{g}'] for s in scales],axis=0)
            top=np.sort(maps,axis=-1)[...,-8:]
            for k,aug in itertools.product((1,4,8),(False,True)):
                method=name(scales,g,k,aug)
                if keep and method not in keep:continue
                out[method]=top[...,-k:].mean(-1)[:,:4 if aug else 2].min(-1)
    return conditions,out


def parse(m):
    scales,g,k,aug=m.split('/')
    return tuple(map(int,scales.split('+'))),int(g[1:]),int(k[1:]),aug=='aug'


def select(summary):
    b=summary[BASE]
    def order(m):
        s=summary[m]
        scales,_,_,_=parse(m)
        return (-(s['small_detect']+s['blur8']),-s['legal'],len(scales),max(scales),m)
    def passed(m):
        s=summary[m]
        return s['small_detect']>b['small_detect'] and s['blur8']>b['blur8'] and s['legal']>=.9
    eligible=[m for m in summary if m!='RGB' and parse(m)[1]<=min(parse(m)[0])//14]
    multi=sorted((m for m in eligible if len(parse(m)[0])>1 and passed(m)),key=order)
    single=sorted((m for m in eligible if len(parse(m)[0])==1),key=lambda m:(not passed(m),order(m)))
    return dict(advance=bool(multi),multi=multi[0] if multi else None,single=single[0],baseline=BASE)


def write(path,rows):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def main(stage):
    read=lambda f:json.loads((HERE/f).read_bytes())
    save=lambda f,o:(HERE/f).write_text(json.dumps(o,indent=2,allow_nan=False))
    scenes=read('scenes.json')
    keep=None
    if stage=='test':
        sel=read('selection.json')
        assert sel['advance']
        sc,g,k,aug=parse(sel['multi'])
        keep={BASE,'RGB',sel['multi'],sel['single'],name(sc,g,k,not aug)}
        keep.update(name((s,),g,k,aug) for s in sc)
    by=defaultdict(list)
    for s in scenes:
        if s['split'] not in (('cal','pilot') if stage=='pilot' else ('test','diagnosis')):continue
        with np.load(HERE/'maps'/(s['scene']+'.npz')) as f:
            cond,vals=scores(f,keep)
        for m,a in vals.items():
            by[m].extend((s['split'],s['scene'],c,s.get('stratum',''),float(v)) for c,v in zip(cond,a))
    thresholds={} if stage=='pilot' else read('thresholds.json')
    rows=[]
    summary={}
    for m,data in by.items():
        if stage=='pilot':
            cal=sorted(v for spl,i,c,t,v in data if spl=='cal' and c in LEGAL)
            assert len(cal)==240
            thresholds[m]=cal[227]
        for spl,i,c,t,v in data:
            rows.append(dict(method=m,split=spl,scene=i,condition=c,stratum=t,score=v,
                             threshold=thresholds[m],accept=int(v<=thresholds[m])))
        if stage=='pilot':
            def rate(conds,stratum=None):
                vals=[v<=thresholds[m] for spl,i,c,t,v in data if spl=='pilot' and c in conds and (not stratum or t==stratum)]
                assert vals
                return float(np.mean(vals))
            summary[m]=dict(legal=rate(LEGAL),blur8=rate(['blur8']),small_detect=1-rate(['replacement'],'1to10'))
    write(HERE/(stage+'_scores.csv.gz'),rows)
    if stage=='pilot':
        save('thresholds.json',thresholds);save('pilot_grid.json',summary);save('selection.json',select(summary))
        return
    rng=np.random.default_rng(20261120)
    metrics=[]; comparisons=[]; retrospective={}
    for m,data in by.items():
        legal=sorted(v for spl,i,c,t,v in data if spl=='test' and c in LEGAL)
        assert len(legal)==480
        retrospective[m]=legal[455]
    for point,th in [('frozen',thresholds),('matched95',retrospective)]:
        vectors={}
        for m,data in by.items():
            groups=defaultdict(lambda:defaultdict(list))
            for spl,i,c,t,v in data:
                if spl=='diagnosis':continue
                success=int(v>th[m]) if c=='replacement' else int(v<=th[m])
                groups[c][i].append(success)
                if c=='replacement':groups[t][i].append(success)
                if c in LEGAL:groups['legal'][i].append(success)
            for cond,items in groups.items():
                ids=sorted(items)
                vec=np.array([np.mean(items[i]) for i in ids])
                n=sum(len(x) for x in items.values());hits=sum(sum(x) for x in items.values())
                if cond=='legal':
                    rep=vec[rng.integers(len(vec),size=(10000,len(vec)))].mean(1)
                    lo,hi=np.quantile(rep,[.025,.975])
                else:
                    lo,hi=binomtest(hits,n).proportion_ci()
                metrics.append(dict(point=point,method=m,condition=cond,success=hits,total=n,rate=hits/n,lo95=lo,hi95=hi))
                vectors[m,cond]=(ids,vec)
        for control in {BASE,sel['single']}:
            for cond in ('1to10','blur8','replacement','legal','blur6','blur10'):
                ids,a=vectors[sel['multi'],cond];ident,b=vectors[control,cond];assert ids==ident
                diff=a-b
                lo,hi=np.quantile(diff[rng.integers(len(a),size=(10000,len(a)))].mean(1),[.025,.975])
                pos=int((diff>0).sum());neg=int((diff<0).sum())
                p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.
                comparisons.append(dict(point=point,control=control,condition=cond,difference=diff.mean(),
                                        lo95=lo,hi95=hi,improved=pos,worsened=neg,p=p if cond!='legal' else ''))
    write(HERE/'confirmation.csv',metrics);write(HERE/'paired.csv',comparisons)
    save('matched95_thresholds.json',retrospective)


if __name__=='__main__':
    assert sys.argv[1] in ('pilot','test')
    main(sys.argv[1])
