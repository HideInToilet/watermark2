"""Run the pinned four-source worker with the prospectively fixed second panel."""
from contextlib import contextmanager
from pathlib import Path
import sys

import draft_four_audit as a
from draft_four_audit import f,p,run,check,pin,load,digest,HERE

PLAN = "57be4af1b96a16a07a9e1c8f0f9492addb2f755dad927cb7c9bd22fcbc2e2765"
CODE = digest(Path(__file__))
ROOT = HERE/"draft_next"/CODE[:16]


def plan():
    pin(HERE/"draft_four.py",a.WORKER)
    pin(HERE/"draft_four_audit.py","3d3cccdb05c6417750d3b92355c9c97a78286be24b904ffc1eba0c85e7634c9a")
    cfg = load(HERE/"draft_next_plan.json",PLAN)
    pin(HERE/"draft_next_plan.py",cfg["script"])
    floor = load(HERE/"draft_floor.json",cfg["floor"])
    check(cfg["cut"]==floor["analysis"]["band"]["cut"]==0.25942843918354125 and
          cfg["protocol"]==f.d.PROTOCOL and cfg["reprompt_indices"]==list(range(4,8)),"Frozen plan")
    return cfg


def identity(slot,source,key):
    return dict(slot=slot,uid=source["uid"],key=key,sources=PLAN,code=CODE,seed=2026121404+slot,
                edit_seed=78004+slot,pc_seed=1800400+100*slot,reprompt=slot+4)


@contextmanager
def panel():
    """Bind the worker and its audit to the same settings for this process only."""
    prior = f.config()
    cfg = plan()
    check(not {v["uid"] for v in cfg["sources"]}.intersection(v["uid"] for v in prior["sources"]),
          "Prompt reuse")
    saved = f.config,f.identity,f.CODE,f.ROOT,f.CUT
    try:
        f.config,f.identity,f.CODE,f.ROOT = lambda:cfg,identity,CODE,ROOT
        f.CUT = dict(f.CUT,projected=cfg["cut"])
        yield cfg
    finally:
        f.config,f.identity,f.CODE,f.ROOT,f.CUT = saved


def advance(summary):
    x = summary["band"]
    return x["clean"]["accept"]==4 and all(
        x["edits"]["accept"]>summary[name]["edits"]["accept"] and
        x["reprompt"]["accept"]<=summary[name]["reprompt"]["accept"] for name in ("appd","dct"))


def verify(units):
    first = load(HERE/"draft_four.json","7ef31afed3772f505a538ca490d2e7e3488f1664d05b7737c0640ef200311803")
    check(not {u["id"]["key"] for u in units}.intersection(u["id"]["key"] for u in first["units"]),
          "Key overlap")
    with panel():
        summary = a.summarize(units)
        return dict(plan=PLAN,worker=CODE,cuts=f.CUT,units=units,summary=summary,advance=advance(summary))


def main(arg):
    if arg=="audit":
        run.inspect()
        with panel():
            units = [a.collect(i) for i in range(4)]
        doc = verify(units)
        run.publish(HERE/"draft_next.json",doc)
        for k,v in doc["summary"].items():
            print(k,[r["accept"] for r in v.values()])
        print("advance",doc["advance"])
    else:
        check(int(arg) in range(4),"Slot")
        with panel():
            f.main(int(arg))


if __name__=="__main__":
    main(sys.argv[1])
