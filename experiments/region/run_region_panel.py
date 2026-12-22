"""Compare matched ClaimBind emissions with a published layout-controlled generator."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from experiments import relation_protocol as p
from experiments import run_relation_panel as run
import region_generator as gen

ROOT = Path(os.environ.get("ROOT","."))
SOURCE = Path(os.environ.get("MULTIDIFFUSION_SOURCE", ROOT/"inputs/multidiffusion/region_git.py"))
WORK = ROOT/"outputs/region22"
PUBLIC = WORK/"public"
PRIVATE = WORK/"private"
ARMS = ("position","color_attr")
TASKS = (*p.ORDINARY,"RepromptSD21","Unsigned")
SAVED = (*TASKS,"WrongKey")
START = time.monotonic()


def ids(arm):
    seq=[i for i,q in enumerate(p.cases()) if q["tag"]==arm]
    if arm not in ARMS or len(seq)!=100:
        raise ValueError("Unexpected study population")
    return seq


def groups(arm):
    seq=ids(arm)
    return [seq[j:j+4] for j in range(0,len(seq),4)]


def background(i):
    return int.from_bytes(p.hash_label(f"region/background/{i}")[:4],"big")


def design():
    old = p.lock(run.__file__)
    materials = []
    for arm in ARMS:
        for i in ids(arm):
            masks,prompts = gen.layout(p.cases()[i])
            materials.append([i,background(i),p.fingerprint(prompts),hashlib.sha256(masks.tobytes()).hexdigest()])
    gen.source(SOURCE)
    return dict(intent=old,upstream=gen.UPSTREAM,revision=gen.REVISION,sha256=gen.SOURCE_SHA,
                files={Path(f).name:p.sha(f) for f in (__file__,gen.__file__)},
                methods="SD 2.1 base vs MultiDiffusion regions with SD 2.1 base, 50 steps, CFG 7.5, 512 squared",
                subjects=list(ARMS),cases_per_arm=100,geometry=p.fingerprint(materials),tasks=list(SAVED),
                controls="Same target and draft noise. Same published generator for both passes and separately unsigned. Wrong key uses next group.",
                extra_conditioning="Two disjoint regions from structured metadata. First class on left for color_attr. No detector-based resampling.",
                background_steps=gen.BOOTSTEPS,cutoff=p.RHO,
                main="All position sources. Five ordinary exact full passes and no full pass under original SD 2.1 Reprompt.",
                secondary="Clean exact full, clean visual support, attrition by layer, unchanged count for colors and same-prompt negatives.",
                inference="Paired by published prompt. Report raw counts, discordances and six issuer groups per tag.",
                note="This tests renderer dependence of the same signature method. No claim of equal image generation cost.")


def lock(create=False):
    path=PUBLIC/"protocol.json"
    plan=design()
    if create:
        PUBLIC.mkdir(exist_ok=True,parents=True)
        PRIVATE.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            p.save(path,plan)
    if json.loads(path.read_bytes())!=plan:
        raise ValueError("Region study changed")
    return p.fingerprint(plan)


def cache(task,group):
    return PRIVATE/f"{task}-{group[0]:03d}.npz"


def observations(group):
    return PRIVATE/f"read-{group[0]:03d}.json"


def progress(phase, group):
    first=ids(p.cases()[group[0]]["tag"])[0]
    n=group[-1]+1-first
    if n==4 or n%20==0:
        print(phase,p.cases()[group[0]]["tag"],n,round(time.monotonic()-START,1),flush=True)


def render(arm, stamp, tasks):
    model=gen.RegionGenerator(SOURCE)
    for task in tasks:
        for group in groups(arm):
            dest=cache(task,group)
            if not dest.exists():
                if task=="release":
                    anchor=run.fetch(cache("anchor",group),stamp,group)["global_vec"]
                imgs=[]
                for j,i in enumerate(group):
                    if task=="draft":
                        z=p.draft(i)["z_draft"]
                    elif task=="release":
                        z=p.issuer(p.keygroup(i)).embed_hybrid(
                            p.draft(i),anchor[j],p.code.pack(p.intent(i)))["z_wm"]
                    elif task=="Unsigned":
                        z=p.unmarked(i)
                    else:
                        raise ValueError("Unknown emission")
                    imgs.append(model.generate(p.cases()[i],z,background(i)))
                if len(set(map(run.pixel,imgs)))!=len(group):
                    raise ValueError("Nonunique emissions")
                run.dump(dest,stamp,group,rgb=np.stack([np.asarray(x) for x in imgs]))
            bank=run.fetch(dest,stamp,group)
            if bank["rgb"].shape!=(len(group),512,512,3) or bank["rgb"].dtype!=np.uint8:
                raise ValueError("Invalid RGB")
            progress(task,group)


def anchor(arm,stamp):
    e=run.network()
    for group in groups(arm):
        dest=cache("anchor",group)
        if not dest.exists():
            rgb=run.fetch(cache("draft",group),stamp,group)["rgb"]
            vectors=np.stack([run.vector(e,Image.fromarray(x)) for x in rgb])
            run.dump(dest,stamp,group,global_vec=vectors)
        v=run.fetch(dest,stamp,group)["global_vec"]
        if v.shape!=(len(group),1280) or not np.isfinite(v).all():
            raise ValueError("Invalid anchor")
        progress("anchor",group)


def invert(arm,stamp):
    sd=run.pipeline()
    for group in groups(arm):
        release=run.fetch(cache("release",group),stamp,group)["rgb"]
        clean=[Image.fromarray(x) for x in release]
        initial=None
        for task in TASKS:
            dest=cache("query-"+task,group)
            if not dest.exists():
                if task=="Clean":
                    imgs=clean
                elif task=="Unsigned":
                    imgs=[Image.fromarray(x) for x in run.fetch(cache(task,group),stamp,group)["rgb"]]
                else:
                    imgs=run.queries(sd,group,clean,initial,task)
                inv=np.stack(sd.invert_batch(imgs,steps=50)).astype(np.float32)
                run.dump(dest,stamp,group,rgb=np.stack([np.asarray(x) for x in imgs]),latent=inv)
            q=run.fetch(dest,stamp,group)
            if q["latent"].shape!=(len(group),4,64,64) or not np.isfinite(q["latent"]).all():
                raise ValueError("Invalid inversion")
            if task=="Clean":
                if not np.array_equal(release,q["rgb"]):
                    raise ValueError("Changed emission")
                initial=q["latent"]
        progress("invert",group)


def verify(arm,stamp):
    e=run.network()
    for group in groups(arm):
        dest=observations(group)
        if not dest.exists():
            data=[]
            for task in TASKS:
                q=run.fetch(cache("query-"+task,group),stamp,group)
                for i,x,z in zip(group,q["rgb"],q["latent"],strict=True):
                    k=p.keygroup(i)
                    data.append(dict(i=i,task=task,**run.observed(e,x,z,k)))
                    if task=="Clean":
                        other=(k+1)%(p.keygroup(p.N-1)+1)
                        data.append(dict(i=i,task="WrongKey",**run.observed(e,x,z,other)))
            p.save(dest,dict(stamp=stamp,records=data))
        b=json.loads(dest.read_bytes())
        if b["stamp"]!=stamp or len(b["records"])!=len(group)*len(SAVED):
            raise ValueError("Incomplete set")
        progress("verify",group)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--arm",choices=ARMS)
    args=parser.parse_args()
    if os.getenv("PILOTBIND_REMOTE")!="1":
        raise RuntimeError("Use the remote research host")
    stamp=lock(args.seal)
    print("region",stamp,flush=True)
    if args.seal:
        return
    import torch
    if torch.cuda.device_count()!=1 or not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-"):
        raise RuntimeError("Select one authorized device by UUID")
    for arm in ((args.arm,) if args.arm else ARMS):
        for stage,extra in ((render,[("draft",)]),(anchor,[]),(render,[("release","Unsigned")]),
                            (invert,[]),(verify,[])):
            stage(arm,stamp,*extra)
            gc.collect()
            torch.cuda.empty_cache()
        print("completed",arm,flush=True)


if __name__=="__main__":
    main()
