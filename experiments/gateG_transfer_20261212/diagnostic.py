"""Post hoc audit of clean rejections. The known draft bits never enter a decision."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

import run
from freeze import HERE,check,digest,pin


def main():
    _,th,_ = run.inspect()
    core,c1 = run.bind(1)
    import panel
    _,_,weights = panel.params()
    ms = c1.ModelSuite(load_dinov2=True,load_lpips=False)
    checks = []
    for i in (0,7,17,23):
        root = HERE/run.PLAN[:16]/"confirm"/str(i)
        doc = json.loads((root/"result.json").read_bytes())
        bid = 6000+i
        arm = root/f"confirm100/block_{bid}/arms"/run.ARM
        with np.load(arm/"rel_features.npz") as ref:
            truth = ref["h_true"][0]
        key = core.BlindGSPP.load(pin(root/f"keys/confirm_block_{bid}.pkl",doc["identity"]["key_sha"]))
        channel = c1.make_channel_c1(run.ARM)
        with Image.open(pin(arm/"images/00.png",doc["release"]["clean"])) as src:
            clean = src.convert("RGB")
        bits = ms.encode_dinov2_128([clean])[0]
        endpoint = ms.invert_plain_ddim([clean],bs=1)[0]
        verdict = core.verify_sample_blind(endpoint,key,channel,is_dct_carrier=False,
             hash_mode="dinov2_128",query_bits=bits,p_j=weights,veto_before_ecc=False)
        check(verdict["sign_detected"] and verdict["eligible_for_accept"],"Blind decode failed on replay")
        _,oracle,valid = core.score_tripwire_weighted_llr(truth,bits,weights)
        check(valid,"Invalid oracle score")
        r = doc["rows"]["clean"]
        checks.append(dict(index=i, source_sha=digest(root/"result.json"), original=r["semantic"],
            replay=float(verdict["score_primary_raw"]), oracle=float(oracle), pc_flag=r["pc_flag"],
            payload_errors=int(np.count_nonzero(verdict["h_dec"] != truth)),
            query_errors=int(np.count_nonzero(bits != truth)), recovered_index=int(verdict["index_hat"])))
    with (HERE/"diagnostic.json").open("x") as stream:
        json.dump(dict(script=digest(Path(__file__)),threshold=th,rows=checks),stream,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
