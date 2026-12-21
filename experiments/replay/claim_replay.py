"""Blind verification, saved separately from the archived decisions."""
import time, os, json, math, hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from claim_archive import load, sha, ROOT, CACHE, OUT, C5
from claimbind.carrier import HybridClaimConfig, HybridClaimCarrier
from claimbind.schema import unpack_l32, COLORS
from claimbind.verifier import GroundedClaimEngine, _crop_with_padding
from claimbind.verifier_v5 import VerifierThresholdsV5, verify_single_claim_v5, score_color_dual_crop_v5
from experiments.run_claimbind_v5 import combine_global_unit

R=ROOT/'cache/CB-reads'
def carrier():
    return HybridClaimCarrier(b"ClaimBind_v5_ForensicKey_2026!",HybridClaimConfig(
        r_core_freeze=18.,r_slot_max=64.,band_edges=((18.,28.),(28.,44.),(44.,64.)),
        gamma_l32_bands=(.38,.58,.64),gamma_global_bands=(.32,.46,.52),slot_reps=120,global_coords=5760))

def models():
    import torch
    assert torch.cuda.device_count()==1 and os.environ['CARD']=='7'
    return GroundedClaimEngine(*(os.environ[k] for k in ('GDINO','CLIP','BLIP','PILOTBIND_SSCD')),device='cuda')

def claims_from(d):
    if not (d['detected'] and d['crc_ok']):return []
    try:return unpack_l32(d['l32_bits'],spatial_grounded=True)
    except ValueError:return []

def inspect_claim(e,im,c):
    """The original verifier plus scale diagnostics separately recorded for color claims."""
    th=VerifierThresholdsV5()
    a=verify_single_claim_v5(e,im,c,th=th,also_legacy_lab=(c.kind=='color'))
    extra=[]
    if c.kind=='color' and 'matched_box' in a:
        for pad in (0.,.25):
            data=score_color_dual_crop_v5(e,_crop_with_padding(im,a['matched_box']['box'],pad_frac=pad),c.cls,th=th)
            p=float(data['p_fused'][COLORS.index(c.value)])
            extra.append(dict(pad=pad,top=data['pred_color'],target=p,gap=float(data['top1_prob'])-p,
                              clip=data['clip_top1'],blip=data['blip_top1']))
    return dict(claim=c.to_dict(),audit=a,scales=extra)

def verify(e,car,im,z):
    x,y=e.extract_global_features(im)
    g=combine_global_unit(x,y,w_sscd=.90)
    dec=car.decode_and_score_blind(z,query_global_unit_vec=g)
    reports=[inspect_claim(e,im,c) for c in claims_from(dec)]
    return dict(detected=bool(dec['detected']),crc_ok=bool(dec['crc_ok']),
                rho=float(dec['rho_global']) if math.isfinite(dec['rho_global']) else None,
                z=float(dec['z_det']),flips=int(dec.get('flips_used',-1) or 0),
                bits=dec['l32_bits'].tolist() if dec['crc_ok'] else None,reports=reports)

def save(p,v):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(v,sort_keys=True,allow_nan=False,default=lambda x:x.tolist()))
    temp.replace(p)

def start():
    t=time.monotonic()
    R.mkdir(parents=True,exist_ok=True)
    rows=load()
    for i in range(0,len(rows),2):assert (CACHE/f'{i:04}.npz').is_file()
    code=sha(Path(__file__))
    lock=json.loads((CACHE/'plan.json').read_bytes())
    car=carrier()
    e=models()
    print('reader ready',len(rows),round(time.monotonic()-t,1),flush=True)
    for i,r in enumerate(rows):
        j=i//2*2
        f=CACHE/f'{j:04}.npz'
        dest=R/(r['uid']+'.json')
        stamp=dict(image=sha(r['path']),z=sha(f),reader=code)
        assert lock['input'][r['uid']]==stamp['image']
        if dest.exists():
            assert json.loads(dest.read_bytes())['stamp']==stamp
            continue
        with np.load(f,allow_pickle=False) as archive:z=archive[r['uid']]
        with Image.open(r['path']) as im:obs=verify(e,car,im.convert('RGB'),z)
        save(dest,dict(stamp=stamp,read=obs))
        if i%32==0 or i+1==len(rows):
            print('read',i+1,len(rows),round(time.monotonic()-t,2),flush=True)
    print('finished',len(rows),flush=True)

if __name__=='__main__':start()
