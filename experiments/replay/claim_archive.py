"""Validate ClaimBind archives and recover blind inversions in their recorded order."""
from pathlib import Path
import os, json, hashlib, time, math
from collections import Counter
import numpy as np
from PIL import Image
ROOT=Path(os.environ['ROOT'])
C5=Path(os.environ['C5'])
C6=Path(os.environ['C6'])
CACHE=ROOT/'cache/CB-inversions'
OUT=ROOT/'outputs/claim'
PREFIX={'Clean':'clean','ObjectRecolor':'recolor','RealisticRecolor':'recolor_real','ObjectRemoval':'removal',
        'BlackBoxImprint':'bb_imprint','RepromptSD21':'reprompt','DiffusionRecolor':'cb_diff_recolor','DiffusionObjectSwap':'cb_diff_swap'}
NORMAL=('Clean','JPEG90','JPEG25','Blur3','Resize0.75')
EDITS=('RealisticRecolor','DiffusionRecolor','DiffusionObjectSwap','ObjectRemoval')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load():
    rows=[]
    for directory,n in [(C5,688),(C6,128)]:
        record,=directory.glob('*records.json')
        summary,=directory.glob('*summary.json')
        assert json.loads(summary.read_bytes())==json.loads((ROOT/'claim/reports'/directory.name/summary.name).read_bytes())
        group=json.loads(record.read_bytes())
        assert len(group)==n
        for r in group:
            r.setdefault('split','test')
            cond=r['condition']
            path=directory/'images'/(PREFIX.get(cond,cond)+'_'+str(r['id'])+'.png')
            assert path.is_file(),path
            r['path']=path
            r['uid']=str(r['id'])+'_'+cond
            assert bool(r['full_pass'])==bool(r['g_pass'] and r['crc_ok'] and r['all_claims_confirmed'])
            rows.append(r)
    assert len(set(r['uid'] for r in rows))==len(rows)
    ids={r['id'] for r in rows if r['split']=='test'}
    assert len(ids)==64
    for c in NORMAL+EDITS:
        assert {r['id'] for r in rows if r['split']=='test' and r['condition']==c}==ids
    return rows
def invert():
    from experiments.run_claimbind_sd21 import SD21Wrapper
    import torch
    assert torch.cuda.device_count()==1 and os.environ['CARD']=='7'
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    rows=load()
    sources={r['uid']:sha(r['path']) for r in rows}
    print('verified',len(rows),'images',len(set(sources.values())), 'unique files',flush=True)
    tag={'input':sources,'steps':50,'batch':2,'code':sha(Path(__file__)),
        'sd':sha(ROOT/'claim/experiments/run_claimbind_sd21.py'),'version':torch.__version__}
    lock=CACHE/'plan.json'
    if lock.exists():assert json.loads(lock.read_bytes())==tag
    else:lock.write_text(json.dumps(tag))
    start=time.monotonic()
    sd=SD21Wrapper(os.environ['PILOTBIND_SD21'],device='cuda')
    for j in range(0,len(rows),2):
        group=rows[j:j+2]
        dest=CACHE/f'{j:04}.npz'
        if dest.exists():
            with np.load(dest,allow_pickle=False) as g:
                assert set(g.files)=={r['uid'] for r in group}
                assert all(np.isfinite(g[k]).all() for k in g.files)
            continue
        imgs=[Image.open(r['path']).convert('RGB') for r in group]
        z=sd.invert_batch(imgs,steps=50)
        assert np.shape(z)==(2,4,64,64) and np.isfinite(z).all()
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,**{r['uid']:v.astype(np.float32) for r,v in zip(group,z,strict=True)})
        tmp.replace(dest)
        if j%32==0 or j+2==len(rows):print('inverted',j+2,round(time.monotonic()-start,2),flush=True)
    print('complete',len(rows),flush=True)
if __name__=='__main__':invert()
