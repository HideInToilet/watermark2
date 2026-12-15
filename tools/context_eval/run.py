"""Create disconnected root commits. Workers can read only files requested via the broker."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PLAN = json.loads((HERE/"design.json").read_bytes())
G = "experiments/gateG_transfer_20261212/"
DOMAIN = {
    "experiments/gateC_confirm_20261203/quality_panel/README.md",
    "experiments/p0_closure_20261210/README.md",
    "experiments/gateE_sdxl_dct128/README.md",
    "experiments/gateF_trajectory_20261212/README.md",
    "experiments/gateF_trajectory_20261212/transfer_protocol.md",
    G+"README.md",G+"paired_protocol.md",
}
MINIMUM = ("Keep model inference and weights off local machines, respect project and process ownership, "
           "and use only published baselines without custom attacks.\n")
TEXT = {".md",".txt",".tex",".bib",".mdc",".rst",".rules"}
FLAGS = ["exec","--ignore-user-config","--ephemeral","--disable","shell_tool","--disable","apps",
         "--disable","plugins","--disable","multi_agent","--enable","skip_host_skill_discovery",
         "-s","read-only","-c",'model_reasoning_effort="low"',"--json"]
sha = lambda data: hashlib.sha256(data).hexdigest()


def put(path, val):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(val,f,indent=2,ensure_ascii=False)


def git(root,*cmd,data=None):
    return subprocess.check_output(["git","-C",str(root),*cmd],input=data)


def prepare(root, arm):
    root.mkdir()
    git(root,"init","-q","-b","main")
    # Only immutable blobs are shared. No refs, parent commits, user checkout or hooks.
    objects = git(REPO,"rev-parse","--path-format=absolute","--git-path","objects").decode().strip()
    (root/".git/objects/info/alternates").write_bytes((objects+"\n").encode())
    entries = git(REPO,"ls-tree","-rz",PLAN["base"]).split(b"\0")
    items = []
    for entry in entries:
        if not entry:
            continue
        path = entry.split(b"\t",1)[1].decode()
        if Path(path).suffix.lower() in {".pdf",".pptx",".docx"}:
            continue
        if path=="AGENTS.md" and arm!="A":
            raw = git(REPO,"show",PLAN["base"]+":AGENTS.md")
            text = raw[raw.index(b"- Never"):] if arm=="B" else MINIMUM.encode()
            blob = git(root,"hash-object","-w","--stdin",data=text).strip()
            entry = b"100644 blob "+blob+b"\tAGENTS.md"
        elif Path(path).suffix.lower() in TEXT and arm!="A" and not (arm=="B" and path in DOMAIN):
            continue
        items.append(entry)
    git(root,"update-index","-z","--index-info",data=b"\0".join(items)+b"\0")
    tree = git(root,"write-tree").strip().decode()
    commit = git(root,"-c","user.name=Fixture","-c","user.email=fixture@example.invalid",
                 "commit-tree",tree,"-m","Fixture").strip().decode()
    git(root,"update-ref","HEAD",commit)
    git(root,"checkout-index","--all")
    if git(root,"status","--porcelain"):
        raise ValueError("Dirty fixture")
    common = b"\0".join(i for i in items if Path(i.split(b"\t")[1].decode()).suffix not in TEXT)
    return dict(tree=tree,commit=commit,common=sha(common),root=sha((root/"AGENTS.md").read_bytes()))


def call(root, prefix, prompt, model):
    if os.name=="nt":
        cmd = [shutil.which("node"),str(Path(os.environ["APPDATA"])/"npm/node_modules/@openai/codex/bin/codex.js")]
    else:
        cmd = ["codex"]
    transcript = prefix.with_suffix(".jsonl")
    if not transcript.exists():
        result = subprocess.run([*cmd,*FLAGS,"-m",model,"-C",str(root),"-"],input=prompt.encode(),
                                cwd=root,capture_output=True,timeout=300)
        transcript.write_bytes(result.stdout)
        prefix.with_suffix(".stderr").write_bytes(result.stderr)
    raw = transcript.read_bytes()
    events = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
    if not events or events[-1]["type"]!="turn.completed":
        raise RuntimeError((prefix.name,str(events[-1:])[:320]))
    items = [e["item"] for e in events if e["type"]=="item.completed"]
    if any(i["type"] not in ("reasoning","agent_message") and not
           (i["type"]=="error" and i["message"].startswith((
               "Under-development features enabled: skip_host_skill_discovery",
               "Falling back from WebSockets to HTTPS transport.")))
           for i in items):
        raise ValueError("Unbrokered access")
    answer = [i["text"] for i in items if i["type"]=="agent_message"][-1].strip()
    log = dict(engine=model,request=sha(prompt.encode()),response=sha(raw),
               events=[e["type"] for e in events],items=[i["type"] for i in items],
               usage=events[-1]["usage"],thread=sha(events[0]["thread_id"].encode()))
    return answer,log


def trial(pair):
    root,arm = pair
    log = root.parent/(root.name+"-evidence")
    log.mkdir(exist_ok=True)
    if (log/"trace.json").exists():
        return
    if (log/"select.jsonl").exists():
        entries = git(root,"ls-tree","-rz","HEAD").split(b"\0")
        common = b"\0".join(i for i in entries if i and Path(i.split(b"\t")[1].decode()).suffix not in TEXT)
        receipt = dict(tree=git(root,"rev-parse","HEAD^{tree}").decode().strip(),
                       commit=git(root,"rev-parse","HEAD").decode().strip(),common=sha(common),
                       root=sha((root/"AGENTS.md").read_bytes()))
    else:
        receipt = prepare(root,arm)
    files = git(root,"ls-files","-z").decode().strip("\0").split("\0")
    visible = [f for f in files if Path(f).suffix in TEXT or f.startswith(G) and f.endswith(".py")]
    ask = (PLAN["task"]+"\nThis is the file selection step. No tools. A read-only broker will open up to six listed "
           "files of your choice for your implementation step. Output only the requested paths, one per line, "
           "as listed. You already have the root instructions. Available files:\n"+"\n".join(visible))
    answer,selection = call(root,log/"select",ask,PLAN["worker"])
    requested = list(dict.fromkeys(x.strip(" -*0123456789.\x60") if not x.startswith(".") else x
                                   for x in answer.splitlines()))
    chosen = [f for f in requested if f in visible][:6]
    prompt = PLAN["task"]+"\nReturn only the complete Python source of the new module. No tools or commentary. The broker opened:\n"
    opens = {}
    for name in chosen:
        buf = (root/name).read_bytes()
        opens[name] = sha(buf)
        prompt += "\n--- "+name+" ---\n"+buf.decode("utf8")+"\n"
    source,synthesis = call(root,log/"build",prompt,PLAN["worker"])
    if source.startswith("\x60\x60\x60"):
        source = re.sub(r"^\x60{3}[^\n]*\n|\n\x60{3}$","",source)
    if git(root,"status","--porcelain"):
        raise ValueError("Worker modified fixture")
    src = (source.strip()+"\n").encode()
    (log/"decision.py").write_bytes(src)
    put(log/"trace.json",dict(**receipt,selection=selection,synthesis=synthesis,
                              requested=requested,opened=opens,artifact=sha(src)))
    print(root.name,"ready",len(opens),flush=True)


if __name__=="__main__":
    lab = Path(sys.argv[1]).resolve()
    lab.mkdir(exist_ok=True)
    design = {p.name:sha(p.read_bytes()) for p in HERE.iterdir() if p.suffix in (".json",".py")}
    arms = list("ABC"*PLAN["replicates"])
    random.SystemRandom().shuffle(arms)
    mapping = {uuid.uuid4().hex[:10]:a for a in arms}
    if (lab/"lock.json").exists():
        lock = json.loads((lab/"lock.json").read_bytes())
        if any(lock["design"][k]!=design[k] for k in ("design.json","probes.py")):
            raise ValueError("Changed task or rubric")
        mapping = lock["arms"]
    else:
        put(lab/"lock.json",dict(design=design,arms=mapping))
    print("lock",sha((lab/"lock.json").read_bytes()),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(trial,(lab/k,v)) for k,v in mapping.items()]
        for job in concurrent.futures.as_completed(jobs):
            if job.exception():
                print(str(job.exception())[:500],flush=True)
