"""Compile per-query results and check denominators without inference."""
from pathlib import Path
from math import comb,log,ceil
import csv,io,json

ROOT=Path(__file__).resolve().parent
EXP=ROOT.parents[1]/"experiments"
G,I,J,K,L,M,N,O,P=[EXP/t for t in ("gateG_transfer_20261212","gateI_blind_20261214",
    "gateJ_transfer_20261214","gateK_archive_20261214","gateL_field_20261214","gateM_slots_20261214",
    "gateN_local_20261215","gateO_precision_20261215","gateP_matched_20261215")]
CONDS=("clean","jpeg25","blur3","erasing25","reprompt_sd21","reprompt_sd15")


def load(p,k="results"):
    return json.loads((p/(k+".json")).read_bytes())


def ensure(ok,label):
    if not ok:
        raise ValueError(label)


def one_sided(k,n,alpha=.05):
    if n==0:
        return None
    if k==n:
        return 1.
    lo,hi=0.,1.
    for _ in range(80):
        p=(lo+hi)/2
        upper=sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if upper>alpha:
            lo=p
        else:
            hi=p
    return hi


def counts():
    rows=load(J)["rows"]
    def ids(cond,rule):
        return {r["uid"] for r in rows if cond(r) and r[rule]}
    good=lambda r:r["condition"] in CONDS[:4]
    fake=lambda r:not good(r)
    raw=ids(fake,"base")
    survivor=ids(fake,"J")
    raw_normal=ids(good,"base")
    losses={r["uid"] for r in rows if good(r) and r["base"] and not r["J"]}
    all_ids={r["uid"] for r in rows}
    ensure((len(rows),len(raw),len(survivor),len(raw_normal),len(losses))==(48,3,1,6,0),"Cross-source counts")
    count=dict(queries=len(rows),sources=len(all_ids),baseline_attack_sources=len(raw),
        surviving_attack_sources=len(survivor),accepted_normal_sources=len(raw_normal),
        sources_with_added_loss=len(losses),conditional_upper=one_sided(len(survivor),len(raw)),
        absolute_loss_upper=one_sided(len(losses),len(all_ids)),conditional_loss_upper=one_sided(len(losses),len(raw_normal)),
        zero_survivors_needed=ceil(log(.05)/log(.99)),zero_losses_needed=ceil(log(.05)/log(.95)))
    ensure(count["zero_survivors_needed"]==299 and count["zero_losses_needed"]==59,"Confidence math")
    return count


def base_row(group,carrier,uid,cond,passed,semantic=None):
    return dict(group=group,carrier=carrier,uid=uid,condition=cond,
       type="正常" if cond in CONDS[:4] else "伪造",base=bool(passed),semantic=semantic)


def production():
    perf=load(I)
    lower=load(I,"sensitivity")["code"]["code_perpendicular"]["low"]
    upper=perf["methods"]["full_Q"]["cut"]
    full={}
    for r,v in zip(load(I,"measurements")["rows"],perf["scores"],strict=True):
        full[r["png"]]=dict(r,H=r["gate_h"],Q=v["full_Q"],V=v["code_perpendicular"])
    full.update({r["png"]:r for r in load(J)["rows"] if r["base"]})
    local={r["png"]:r["primary"] for r in load(N)["rows"]}
    extra={r["png"]:r for r in load(L)["rows"]}
    matched={(r["uid"],r["condition"]):r for r in load(P)["rows"]}
    for r in full.values():
        png=r["png"]
        path=matched[(r["uid"],r["condition"])]
        h=r["H"]
        r.update(q_pass=h and (r["amplitude"]>.003 or r["Q"]<=upper),
                 v_pass=h and r["V"]>=lower,cut=lower,
                 derivative=extra[png]["z_L"],field_v=extra[png]["z_perpendicular"],local=local[png])
        for key in ("batch8","fp32"):
            r["V_"+key]=path[key]["V4"]
            r["pass_"+key]=path[key]["V4_pass"]
        if path["panel"]!="dev":
            ensure(r["q_pass"]==path["original"]["Q4_pass"] and r["v_pass"]==path["original"]["V4_pass"],
                   "Frozen decision")
    def rowout(t,r):
        return dict(t,**{k:r[k] for k in ("H","Q","q_pass","V","cut","v_pass","early","amplitude","late",
                    "derivative","field_v","local","V_batch8","pass_batch8","V_fp32","pass_fp32")})
    for r in list(full.values()):
        if r.get("panel")=="dev":
            x=base_row("I 开发","Full-SSCD",r["uid"],r["condition"],True,r["semantic"])
            yield rowout(x,full.pop(r["png"]))
    older=load(G,"draft_four")["units"]+load(G,"draft_next")["units"]
    newer=[u for b in load(J,"panel")["batches"] for u in b["units"]]
    for label,units in (("I 旧复核",older),("J 新来源",newer)):
        for u in units:
            for cond in CONDS:
                data=u["arms"]["full"][cond]
                t=data["row"]["raw"]
                x=base_row(label,"Full-SSCD",u["id"]["uid"],cond,t["accept"],t["score"])
                if x["base"]:
                    yield rowout(x,full.pop(data["png"]))
                else:
                    yield dict(x,H=False,q_pass=False,v_pass=False)
    ensure(not full,"Missing Full observations")
    for name,label in (("full_panel","K 固定编号"),("reprompt_challenge","K 历史挑战")):
        inst={r["rgb"]:r for r in load(K,name)["rows"]}
        for r in load(G,name)["rows"]:
            meta=r["identity"]
            if meta["condition"] not in CONDS:
                continue
            x=base_row(label,"Full-SSCD",meta["uid"],meta["condition"],r["base"],r.get("score"))
            if x["base"]:
                d=inst.pop(r["rgb"])
                x.update({k:d[k] for k in ("H","early","amplitude","late","V","cut")},v_pass=d["stacked"])
            else:
                x.update(H=False,v_pass=False)
            yield x
        ensure(not inst,"Missing historical observations")
    study=load(M)["dct"]
    guard=load(M,"robustness")
    for r in study["rows"]+guard["normal_rows"]:
        label={"dev":"M 开发","test":"M 历史挑战","guard":"M 正常复核"}[r["panel"]]
        x=base_row(label,"DCT-128",r["uid"],r["condition"],True,r["semantic"])
        x.update({k:r[k] for k in ("H","early","amplitude","late","T","quadratic")},
                 T_pass=r["H"] and r["T"]<=study["results"]["T"]["cut"],
                 quadratic_pass=r["H"] and r["quadratic"]<=study["results"]["quadratic"]["cut"])
        yield x


def pairs():
    panel=load(J,"panel")
    for b in panel["batches"]:
        for u in b["units"]:
            for name,arm in u["arms"].items():
                for cond in CONDS:
                    d=arm[cond]
                    x=d["row"]
                    yield dict(uid=u["id"]["uid"],carrier=name,condition=cond,accepted=x["raw"]["accept"],
                           original_threshold=panel["cuts"][name],score=x["raw"]["score"],pc_flag=x["pc"],
                           veto=x["veto"],bit_errors=x["raw"]["errors"],png_sha256=d["png"])


HEADERS={"group":"组别","carrier":"载体","uid":"来源","condition":"条件","type":"类别","base":"原始通过",
 "H":"H后通过","q_pass":"H加窗口Q通过","v_pass":"H加低V通过","T_pass":"H加T通过",
 "quadratic_pass":"H加二阶项通过","semantic":"原始语义分","early":"起点余量","amplitude":"幅度余量",
 "late":"后段分数","Q":"完整模板Q","V":"编码V","cut":"V下界","derivative":"去噪导数L",
 "field_v":"去噪导数垂直能量","local":"位置二阶分数","T":"DCT合并T","quadratic":"DCT二阶项",
 "V_batch8":"批量8配套V","pass_batch8":"批量8配套通过","V_fp32":"单精度配套V","pass_fp32":"单精度配套通过"}


def data(rows,columns):
    s=io.StringIO(newline="")
    w=csv.writer(s,lineterminator="\r\n")
    w.writerow(columns.values())
    for row in rows:
        ensure(set(row).issubset(columns),"Unexpected column")
        w.writerow([int(row[k]) if type(row.get(k)) is bool else row.get(k) for k in columns])
    return s.getvalue().encode("utf-8-sig")


DCT_COLUMNS={"panel":"分组","uid":"来源","condition":"条件","kind":"类别","base":"原始通过",
 "early":"起点余量","amplitude":"幅度余量","early_amplitude":"起点和幅度通过","window":"进入后段窗口",
 "late":"后段分数L","quadratic":"二阶项T2","sum_z":"开发标准分之和",
 "H":"原H通过","pass_sum":"标准分之和通过","pass_quadratic":"只用二阶项通过",
 "pass_either":"通过（任一项超限即拒）","pass_both":"通过（同时超限才拒）","rgb":"RGB_SHA256"}


def dct_rows():
    study=load(EXP/"gateR_regen_20261215")
    rows=[]
    for r in study["rows"]:
        x={k:r.get(k) for k in ("uid","condition","early","amplitude","window","late","quadratic","sum_z","rgb")}
        c=r["condition"]
        x["kind"]="伪造" if c.startswith("reprompt") else "合法重生成" if c=="regen_s06" else "正常"
        x["panel"]={"dev":"开发","history":"历史","guard":"外部正常"}[r["panel"]]
        for k,y in r["pred"].items():
            x[k if k in ("base","early_amplitude","H") else "pass_"+k]=y
        ensure(x["base"] and x["window"]==(x["early_amplitude"] and x["amplitude"]<=.003),"DCT eligibility")
        ensure(not x["window"] or x["quadratic"] is not None,"DCT window")
        for k,y in (("H",x["late"]>.06),("pass_sum",x["window"] and x["sum_z"]>study["cut"]),
                    ("pass_quadratic",x["window"] and x["quadratic"]>study["qc"])):
            ensure(x[k]==(x["early_amplitude"] and not (x["window"] and y)),"DCT decision")
        ensure(x["pass_either"]==(x["H"] and x["pass_quadratic"]),"DCT union")
        ensure(x["pass_both"]==(x["H"] or x["pass_quadratic"]),"DCT intersection")
        rows.append(x)
    test=[x for x in rows if x["panel"]!="开发"]
    ensure(len({x["rgb"] for x in rows})==len(rows)==154 and len(test)==132,"DCT groups")
    ensure(sum(x["window"] for x in test)==15,"DCT window size")
    for k,a in study["fixed"].items():
        col="pass_"+k if k in ("sum","quadratic","either","both") else k
        for category,metric in [("伪造","survive"),("正常","lost"),("合法重生成","legal_lost")]:
            ensure(sum(x[col]==(category=="伪造") for x in test if x["kind"]==category)==a[metric],
                   "DCT aggregate "+metric)
    return rows


def outputs():
    main=list(production())
    paired=list(pairs())
    ensure(len(main)==293 and len(paired)==192,"Sample count")
    ensure(len({(t["group"],t["uid"],t["condition"]) for t in main})==len(main),"Duplicate")
    ensure(len({t["png_sha256"] for t in paired})==192,"Duplicate PNG")
    for group,base,h,low in [("I 旧复核",(28,2),(28,1),(28,0)),("J 新来源",(19,4),(19,2),(19,2)),
           ("K 固定编号",(23,3),(23,1),(22,1)),("K 历史挑战",(21,8),(21,1),(20,1))]:
        for method,pair in [("base",base),("H",h),("v_pass",low)]:
            ensure(tuple(sum(t[method] for t in main if t["group"]==group and t["type"]==label)
                         for label in ("正常","伪造"))==pair,group+method)
    return {"dct154.csv":data(dct_rows(),DCT_COLUMNS),
            "queries.csv":data(main,HEADERS),"paired192.csv":data(paired,{k:k for k in paired[0]}),
            "source_counts.json":(json.dumps(counts(),indent=2,allow_nan=False)+"\n").encode()}


def check():
    for name,raw in outputs().items():
        ensure((ROOT/name).read_bytes()==raw,"Export mismatch "+name)


if __name__=="__main__":
    for name,raw in outputs().items():
        (ROOT/name).write_bytes(raw)
        print(name,len(raw))
    check()
