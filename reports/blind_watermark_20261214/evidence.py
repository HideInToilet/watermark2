"""Lossless storage for large numerical arrays in the experiment record."""
from pathlib import Path
from hashlib import sha256
import lzma
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = HERE/"arrays.json"
LIMIT = 4600000


def check(x,why):
    if not x:
        raise ValueError(why)


def put(blob,p):
    if p.exists():
        check(p.read_bytes()==blob,"Existing archive differs: "+p.name)
    else:
        with p.open("xb") as h:
            h.write(blob)


def pack(paths):
    current = json.loads(INDEX.read_bytes()) if INDEX.is_file() else {}
    for item in paths:
        p = Path(item).resolve()
        check(p.is_relative_to(ROOT/"experiments") and p.suffix==".json","Expected numeric input")
        name = p.relative_to(ROOT).as_posix()
        raw = p.read_bytes()
        blob = lzma.compress(raw,preset=5)
        parts = []
        for i in range(0,len(blob),LIMIT):
            part = blob[i:i+LIMIT]
            suffix = ".xz" if len(blob)<=LIMIT else ".xz."+str(i//LIMIT+1).zfill(3)
            out = p.with_name(p.name+suffix)
            put(part,out)
            parts.append(dict(file=out.name,sha256=sha256(part).hexdigest()))
        current[name]=dict(parts=parts,sha256=sha256(raw).hexdigest(),bytes=len(raw))
        print(name,len(raw),len(blob),flush=True)
    INDEX.write_bytes((json.dumps(current,indent=2,sort_keys=True)+"\n").encode())
    for parent in {Path(name).parent for name in current}:
        fixed = sorted("/"+Path(k).name for k in current if Path(k).parent==parent)
        dest = ROOT/parent/".gitignore"
        if dest.is_file():
            check(set(dest.read_text().splitlines()).issubset(fixed),"Unexpected local ignore rules")
        dest.write_bytes(("\n".join(fixed)+"\n").encode())


def ensure_raw(only=None):
    """Honor existing bytes and reject any mismatch before computing a score."""
    index = json.loads(INDEX.read_bytes())
    count = 0
    for name,m in index.items():
        path = ROOT/name
        if only is not None and path.parent.resolve()!=Path(only).resolve():
            continue
        check(path.resolve().is_relative_to(ROOT/"experiments"),"Outside experiment")
        pieces=[]
        for meta in m["parts"]:
            p=path.with_name(meta["file"])
            raw=p.read_bytes()
            check(sha256(raw).hexdigest()==meta["sha256"],"Corrupt part "+p.name)
            pieces.append(raw)
        data=lzma.decompress(b"".join(pieces))
        check(len(data)==m["bytes"] and sha256(data).hexdigest()==m["sha256"],"Damaged array "+name)
        put(data,path)
        count+=1
    return count


if __name__=="__main__":
    print("Validated",ensure_raw(),"measurement arrays")
