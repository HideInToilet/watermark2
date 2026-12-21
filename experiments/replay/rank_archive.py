"""Run a fixed local recognition check on all blinded crops from the replay."""
from claim_archive import ROOT, OUT, sha, load
from claimbind import object_rank as rank
from pathlib import Path
from PIL import Image
import numpy as np
import hashlib, time, json, os

R=ROOT/'cache/CB-reads'
D=ROOT/'cache/CB-rank'
def digest(f):
    h=hashlib.sha256()
    with open(f,'rb') as src:
        for block in iter(lambda:src.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def record(r):
    result=json.loads((R/(r['uid']+'.json')).read_bytes())
    assert result['stamp']['image']==sha(r['path'])
    return result['read']
def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    rows=load()
    D.mkdir(exist_ok=True)
    begin=time.monotonic()
    root=Path(os.environ['PILOTBIND_CLIP'])
    mark=dict(protocol=sha(Path(__file__)),check=sha(Path(rank.__file__)),
              assets={k:digest(root/k) for k in ['model.safetensors','config.json','preprocessor_config.json','tokenizer.json']},
              reader=sha(ROOT/'claim_replay.py'),rows=len(rows),limit=rank.LIMIT,comparison='unchanged replay, plus rank <=3, with exact counts separately',
              repeats='archived diagnostic only; no threshold selection from the trial')
    dest=D/'protocol.json'
    if dest.exists():assert json.loads(dest.read_bytes())==mark
    else:dest.write_text(json.dumps(mark))
    scorer=rank.ObjectRank()
    print('ready',len(rows),round(time.monotonic()-begin,1),flush=True)
    for start in range(0,len(rows),8):
        path=D/f'{start:04}.json'
        if path.exists():continue
        batch=rows[start:start+8]
        group={}
        crops=[]
        slots=[]
        for r in batch:
            q=record(r)
            group[r['uid']]=[]
            with Image.open(r['path']) as im:
                im=im.convert('RGB')
                for x in q['reports']:
                    cls=x['claim']['class']
                    a=x['audit']
                    item=dict(kind=x['claim']['type'],rank=None,exact_count=None)
                    group[r['uid']].append(item)
                    if item['kind']=='count':
                        item['exact_count']=a['n_det']==x['claim']['value']==a['vlm_cnt']
                    elif 'matched_box' in a:
                        crops.append(rank.crop(im,a['matched_box']['box']))
                        slots.append((cls,item))
        for (cls,item),s in zip(slots,scorer.score(crops),strict=True):
            item.update(rank=rank.position(s,cls),scores=s.tolist())
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(group,allow_nan=False))
        tmp.replace(path)
        if start%64==0:print(start+len(batch),round(time.monotonic()-begin,1),flush=True)
    print('finished',len(rows),round(time.monotonic()-begin,1),flush=True)
if __name__=='__main__':run()
