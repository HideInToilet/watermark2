"""Execute unchanged paired release and verification on the next eight sources."""
from pathlib import Path
from hashlib import sha256
from contextlib import contextmanager
import os
import sys
import argparse
import json

HERE = Path(__file__).resolve().parent
G = HERE.parent/"gateG_transfer_20261212"
I = HERE.parent/"gateI_blind_20261214"
SOURCE = "ca93098c2eeb9dd4cd108b683bb667d63cd43a64fb39ecae07c37a27fec8c86f"


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def verify(plan):
    if sys.platform!="linux" or HERE != Path("/data/liyanlei/watermark2_exp/gateJ_transfer_20261214"):
        raise RuntimeError("196 only")
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    if digest(HERE/"plan.json")!=plan:
        raise ValueError("Plan pin")
    files = json.loads((HERE/"plan.json").read_bytes())["files"]
    for f,h in files.items():
        if digest(HERE/f)!=h:
            raise ValueError(f)
    sys.path[:0] = [str(G),str(I)]
    import draft_four_audit as audit
    audit.run.inspect()
    audit.f.config()
    return audit


@contextmanager
def batch(a, plan, group):
    if group not in (0,1):
        raise ValueError("Batch")
    f = a.f
    cfg = a.load(HERE/"sources.json",SOURCE)
    a.check(cfg["offset"]==412 and cfg["reprompt_indices"]==list(range(8,16)) and
            cfg["protocol"]==f.d.PROTOCOL, "Stream")
    cfg["sources"] = cfg["sources"][group*4:group*4+4]
    def identity(slot,source,key):
        j = 8+group*4+slot
        return dict(slot=slot,uid=source["uid"],key=key,sources=SOURCE,code=digest(Path(__file__)),
                    seed=2026121400+j,edit_seed=78000+j,pc_seed=1800000+100*j,reprompt=j,
                    plan=plan,group=group)
    prior = f.config, f.identity, f.ROOT
    f.config, f.identity, f.ROOT = lambda: cfg, identity, HERE/plan[:16]/str(group)
    try:
        yield f
    finally:
        f.config,f.identity,f.ROOT = prior


def audit_all(a,plan):
    batches = []
    keys = set()
    for name,pin in (("draft_four","7ef31afed3772f505a538ca490d2e7e3488f1664d05b7737c0640ef200311803"),
                     ("draft_next","054dc5a186b8834c1672bc382aa3f4020a14fe72932c1bb4c3ee2c6903a7dced"),
                     ("draft_results8","bb4c3100cb7172ef5bea43cf50c2a97004eac6e29f2b65d4aabbdf9cfda48292")):
        keys.update(u["id"]["key"] for u in a.load(G/(name+".json"),pin)["units"])
    for g in (0,1):
        with batch(a,plan,g) as f:
            units = [a.collect(i) for i in range(4)]
            summary = a.summarize(units)
            for u in units:
                key = u["id"]["key"]
                a.check(key not in keys,"Key overlap")
                keys.add(key)
            batches.append(dict(group=g,units=units,summary=summary))
    out = HERE/plan[:16]/"panel.json"
    a.run.publish(out,dict(plan=plan,batches=batches,cuts=a.f.CUT))
    print("AUDIT",digest(out),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("action",choices=["run","audit","check"])
    parser.add_argument("--gpu",type=int,choices=range(4))
    parser.add_argument("--group",type=int,choices=range(2))
    args = parser.parse_args()
    a = verify(args.plan)
    if args.action=="run":
        with batch(a,args.plan,args.group) as f:
            if not (f.ROOT/str(args.gpu)/"done.json").exists():
                f.main(args.gpu)
            a.collect(args.gpu)
    elif args.action=="audit":
        audit_all(a,args.plan)
    else:
        print("Pinned worker and source stream", SOURCE)
