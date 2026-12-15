"""Resolve the pinned Gate I geometry module before loading the legacy panel."""
import argparse
import sys
import fresh

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan")
    parser.add_argument("gpu",type=int,choices=range(4))
    parser.add_argument("group",type=int,choices=range(2))
    args = parser.parse_args()
    sys.path[:0] = [str(fresh.I),str(fresh.I.parent/"gateH_late_20261214")]
    import geometry
    import readout
    audit = fresh.verify(args.plan)
    audit.check(geometry.__file__==str(fresh.I/"geometry.py") and
                geometry.NEW==(37,10,22,47),"Measurement module")
    readout.read(audit,args.plan,args.gpu,args.group)
