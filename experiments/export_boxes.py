"""Export the two localization boxes for clean direction questions only."""

import json

from experiments import relation_protocol as p
from experiments import run_relation_panel as run


def main():
    key = p.lock(run.__file__)
    ref = json.loads((p.PUBLIC / "grounding_protocol.json").read_bytes())
    if ref["base"] != key:
        raise ValueError("Wrong source")
    out = []
    for group in p.groups():
        path = p.CACHE / "known_claims" / f"{group[0]:03d}.json"
        d = json.loads(path.read_bytes())
        if d["stamp"] != p.fingerprint(ref) or d["read"] != p.sha(run.record(group)):
            raise ValueError("Unmatched visual query")
        for r in d["records"]:
            i = r["i"]
            if r["task"] != "Clean" or p.cases()[i]["tag"] != "position":
                continue
            out.append(
                dict(
                    i=i,
                    image=r["image"],
                    direction=p.intent(i).relation,
                    boxes=[x.get("box") for x in r["checks"]],
                )
            )
    if len(out) != 100:
        raise ValueError("Incomplete direction cases")
    dest = p.PUBLIC / "boxes.json"
    p.save(dest, out)
    print(p.sha(dest))


if __name__ == "__main__":
    main()
