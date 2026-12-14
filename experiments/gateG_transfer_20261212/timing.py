"""Single-pass verification of eight fixed pilot PNGs on one idle GPU on 196."""
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image

import run
from freeze import HERE, check, digest, pin
import two_state as ts


def invert(ms, image):
    first = []
    original = ms.inv_sched.step
    count = 0
    def capture(output,t,sample,**kwargs):
        nonlocal count
        if count == 0:
            first.append(sample.detach().clone())
        count += 1
        return original(output,t,sample,**kwargs)
    ms.inv_sched.step = capture
    try:
        endpoint, = ms.invert_plain_ddim([image],bs=1)
    finally:
        ms.inv_sched.step = original
    check(count==50 and len(first)==1,"Unexpected scheduler trace")
    return first[0][0].float().cpu().numpy(),endpoint


def main():
    plan,th,pc = run.inspect()
    core,c1 = run.bind(1)
    import torch
    import panel
    import stageC2_pgd_pc as c2
    import audit
    _,_,pj = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    check(c2.inspect_purifier_metadata(ms)==pc["purifier_metadata"],"PC metadata")
    channel = c1.make_channel_c1(run.ARM)
    pilot = json.loads((HERE/"pilot.json").read_bytes())
    results = []
    for i,entry in enumerate(pilot["evidence"]):
        root = HERE/run.PLAN[:16]/"pilot"/str(i)
        doc = json.loads(pin(root/"result.json",entry["result_sha"]).read_bytes())
        bid = 5000+i
        key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",doc["identity"]["key_sha"]))
        folder = root/f"confirm100/block_{bid}/arms"/run.ARM
        for name,path,sha in (("clean","images/00.png",doc["release"]["clean"]),
            ("s150","imprint_live/sibling_imprint/00_s150.png",doc["fidelity"]["sha256_s150"])):
            with Image.open(pin(folder/path,sha)) as src:
                image = src.convert("RGB")
            r = doc["rows"][name]
            torch.cuda.synchronize()
            t = perf_counter()
            bits = ms.encode_dinov2_128([image])[0]
            purified = c2.purify_batch_pc(ms,[image],base_seed=r["pc_seed"])
            drift = c2.pc_drift_dinov2(bits,ms.encode_dinov2_128(purified)[0])["ham_bits"]
            first,end = invert(ms,image)
            decoded = core.verify_sample_blind(end,key,channel,is_dct_carrier=False,hash_mode="dinov2_128",
                query_bits=bits,p_j=pj,veto_before_ecc=False,thresholds_primary={"matched92":th})
            base = decoded["verdicts_primary"]["matched92"]=="Watermarked" and drift<=pc["dinov2_128_ham_q99"]
            torch.cuda.synchronize()
            base_ms = 1000*(perf_counter()-t)
            def apply():
                return ts.apply(base,first,end,decoded,key,channel,core.latent_to_dct)
            decision, score = apply()
            durations = []
            for _ in range(20):
                start = perf_counter()
                check(apply() == (decision,score),"Nondeterministic CPU readout")
                durations.append(1000*(perf_counter()-start))
            ref = audit.replay(r,plan["rule"],th,pc["dinov2_128_ham_q99"])
            results.append(dict(i=i,condition=name,base=base,accepted=decision,reference=ref["source_only"],
                base_match=base==ref["base"], pc_match=drift==r["drift"], decision_match=decision==ref["source_only"],
                score=score, reference_score=r["scores"].get("two_state"),
                baseline_with_capture_ms=base_ms, median_extra_cpu_ms=median(durations)))
            print(i,name,base,decision,round(median(durations),3),flush=True)
    check(len(results)==8,"Pilot coverage")
    with (HERE/"timing.json").open("x") as stream:
        json.dump(dict(script=digest(Path(__file__)),module=digest(Path(ts.__file__)),plan=run.PLAN,
             device=torch.cuda.get_device_name(0), n_repeats=20, rows=results),stream,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
