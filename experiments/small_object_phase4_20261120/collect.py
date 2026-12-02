"""Extract reference-query distance maps once per frozen scene on 249."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=Path('/data0/liyanlei/watermark_research')
P1=ROOT/'runs/rgb_moments_phase1_20261120'
P2=ROOT/'runs/rgb_moments_phase2_20261120'
P3=ROOT/'runs/local_semantics_phase3_20261120'
sys.path[:0]=[str(P1),str(P2),str(ROOT/'runs/order_capsule_confirmation_20261115')]
from generate import idle_gpu
from prepare import read, hashfile

SIZES=(224,336,448)
GRIDS=(8,16,32)
LEGAL=('jpeg','blur8','noise','crop','resize')


def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(p)


def inventory():
    src=read(HERE/'images/manifest.json')
    history=[x for x in read(P2/'public_manifest.json') if x['group']=='replacement']
    history+=read(P3/'additional_manifest.json')
    prior={int(r['scene']) for r in history}
    assert not prior.intersection(int(r['scene']) for r in src)
    blocked=prior|{int(r['scene']) for r in src}
    photos=sorted((p for p in (ROOT/'datasets/coco_test2017_official/test2017').glob('*.jpg')
                   if int(p.stem) not in blocked),key=lambda p:hashlib.sha256(('sosa4-coco/'+p.name).encode()).digest())[:168]
    assert len(photos)==168
    rows=[]
    for j,p in enumerate(photos):
        rows.append(dict(scene='coco'+p.stem,split='cal' if j<48 else 'pilot' if j<72 else 'test',
                         file=str(p),sha=hashfile(p),seed=20261120+j))
    for r in src:
        i=r['id']
        rows.append(dict(scene='mb'+r['scene'],split=r['split'],area=r['area'],stratum=r['stratum'],
                         file=str(HERE/f'images/{i}_source_img.img'),sha=r['sha256']['source_img'],
                         query=str(HERE/f'images/{i}_target_img.img'),qsha=r['sha256']['target_img']))
    import csv
    with (P3/'mask_sizes.csv').open() as f:
        areas={int(r['item']):float(r['masked_fraction']) for r in csv.DictReader(f)}
    for r in history:
        if r['item'] not in (25,90,151,180):
            continue
        folder=P2/'author' if r['item']<100 else P3/'additional'
        rows.append(dict(scene='dev'+str(r['item']),split='diagnosis',area=areas[r['item']],stratum='diagnosis',
                         file=str(folder/r['files']['ref']),sha=r['sha256']['ref'],
                         query=str(folder/r['files']['output']),qsha=r['sha256']['output']))
    assert len({r['scene'] for r in rows})==len(rows)
    return rows


def main(stage):
    import torch
    if stage in ('test','bench'):
        assert read(HERE/'selection.json')['advance']
    for gpu in (4,5,7):
        uuid=idle_gpu(gpu)
        if uuid:
            break
    else:
        raise SystemExit('No idle permitted GPU')
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    from torch.nn import functional as N
    from torchvision.transforms import functional as F
    from transformers import Dinov2Model
    import evaluate as old
    from order_recovery_data import waves_module
    torch.set_num_threads(2)
    cfg=ROOT/'models/sembind/dinov2-giant'
    model=Dinov2Model.from_pretrained(cfg,local_files_only=True,torch_dtype=torch.float16).cuda().eval()
    norm=read(cfg/'preprocessor_config.json')
    geom,waves=old.official_geometry(),waves_module()
    maps=HERE/'maps'
    maps.mkdir(exist_ok=True)
    inv=HERE/'scenes.json'
    if not inv.exists():
        save(inv,inventory())
    scenes=read(inv)
    measurements=[]
    def encode(im,res,grids=GRIDS):
        torch.cuda.synchronize()
        start=time.perf_counter()
        x=F.normalize(F.to_tensor(im.resize((res,res),Image.Resampling.BICUBIC)),
                      norm['image_mean'],norm['image_std']).cuda().half()[None]
        torch.cuda.reset_peak_memory_stats()
        token=model(x).last_hidden_state[:,1:].float()
        native=res//14
        x=token.transpose(1,2).reshape(1,1536,native,native)
        torch.cuda.synchronize()
        latency=time.perf_counter()-start
        cells={}
        for g in grids:
            y=N.adaptive_avg_pool2d(x,(g,g)) if g<=native else N.interpolate(x,(g,g),mode='bilinear',align_corners=False)
            cells[g]=N.normalize(y.flatten(2).transpose(1,2)[0],dim=-1)
        torch.cuda.synchronize()
        return cells,latency,torch.cuda.max_memory_allocated()/2**20
    def blur(im,r,seed):
        return waves.apply_distortion([im],'blurring',strength=r/20,distortion_seed=seed)[0]
    def load(path,h):
        assert hashfile(Path(path))==h
        with Image.open(path) as im:return im.convert('RGB')
    if stage=='bench':
        from analyze import BASE,parse
        selection=read(HERE/'selection.json')
        methods=list(dict.fromkeys(['RGB',BASE,selection['single'],selection['multi']]))
        timing=[]
        with torch.inference_mode():
            for j,s in enumerate([s for s in scenes if s['split']=='cal'][:17]):
                im=load(s['file'],s['sha']).resize((512,512),Image.Resampling.BICUBIC)
                q=blur(im,8,s['seed'])
                for m in methods[j%len(methods):]+methods[:j%len(methods)]:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    if m=='RGB':
                        ref=old.feature(im)
                        tick=time.perf_counter()
                        old.distances(ref,old.feature(q))['local']
                        peak=0.
                    else:
                        scales,g,k,aug=parse(m)
                        views=[im,F.to_pil_image(geom['center_crop'](F.to_tensor(im),.5))]
                        if aug:views.extend([blur(im,4,s['seed']),blur(im,12,s['seed'])])
                        refs={res:[encode(v,res,(g,))[0][g] for v in views] for res in scales}
                        torch.cuda.synchronize()
                        tick=time.perf_counter()
                        ds=[]
                        peak=0.
                        for res in scales:
                            qf,_,mem=encode(q,res,(g,))
                            peak=max(peak,mem)
                            ds.append(torch.stack([(1-(v*qf[g]).sum(-1)).clamp_min(0) for v in refs[res]]))
                        torch.stack(ds).mean(0).topk(k,dim=-1).values.mean(-1).min().item()
                        peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
                        del refs,ds,qf
                    end=time.perf_counter()
                    if j:timing.append(dict(scene=s['scene'],method=m,register_ms=1000*(tick-start),
                                            query_ms=1000*(end-tick),query_peak_mib=peak))
        save(HERE/'timing.json',dict(gpu=gpu,device=torch.cuda.get_device_name(),batch=1,rows=timing))
        return
    with torch.inference_mode():
        for s in scenes:
            if s['split'] not in (('pilot','cal') if stage=='pilot' else ('test','diagnosis')):
                continue
            dest=maps/(s['scene']+'.npz')
            if dest.exists():continue
            ref=load(s['file'],s['sha'])
            seed=s.get('seed',20261120)
            if 'query' in s:
                queries={'replacement':load(s['query'],s['qsha'])}
            else:
                ref=ref.resize((512,512),Image.Resampling.BICUBIC)
                x=F.to_tensor(ref)
                queries={'jpeg':waves.apply_distortion([ref],'compression',strength=.4,distortion_seed=seed)[0],
                         'blur8':blur(ref,8,seed),'noise':waves.apply_distortion([ref],'noise',strength=.4,distortion_seed=seed)[0],
                         'crop':F.to_pil_image(geom['center_crop'](x,.5)),
                         'resize':F.to_pil_image(geom['resize'](x,.7)),
                         'blur6':blur(ref,6,seed),'blur10':blur(ref,10,seed)}
            views=[ref,F.to_pil_image(geom['center_crop'](F.to_tensor(ref),.5)),blur(ref,4,seed),blur(ref,12,seed)]
            out={'conditions':np.array(list(queries))}
            rgb=old.feature(ref)
            out['rgb']=np.array([old.distances(rgb,old.feature(im))['local'] for im in queries.values()])
            bench=[]
            for size in SIZES:
                ref_features=[encode(im,size)[0] for im in views]
                vals={g:[] for g in GRIDS}
                for im in queries.values():
                    q,sec,mib=encode(im,size)
                    bench.append((size,sec,mib))
                    for g in GRIDS:
                        vals[g].append(torch.stack([(1-(v[g]*q[g]).sum(-1)).clamp_min(0) for v in ref_features]).cpu().numpy())
                for g,v in vals.items():
                    out[f's{size}g{g}']=np.array(v)
                del ref_features,q
            out['encoder_timing']=np.array(bench)
            tmp=dest.with_suffix('.partial')
            with tmp.open('wb') as f:np.savez_compressed(f,**out)
            tmp.replace(dest)
            measurements.append(s['scene'])
    save(HERE/(stage+'_run.json'),dict(gpu=gpu,uuid=uuid,model=str(cfg),torch=torch.__version__,
                                      device=torch.cuda.get_device_name(),new_scenes=measurements))


if __name__=='__main__':
    assert sys.argv[1] in ('pilot','test','bench')
    main(sys.argv[1])
