"""Reconstruct the four evidence files from per-case records on 196 in run order."""
import json
from pathlib import Path

import binding_audit
import rebind
import run
from freeze import HERE, check, digest, pin


def gather(script, folder, indices, nested):
    sha = digest(HERE/script)
    items = []
    for i in indices:
        base = HERE/folder/sha[:16]
        path = base/str(i)/"result.json" if nested else base/f"{i}.json"
        item = json.loads(path.read_bytes())
        check(item["script"]==sha and item["index"]==i,"Mismatched record")
        if folder=="rebind4":
            pin(path.parent/"selected.png",item["selected_png"])
        if folder=="paired_rp":
            for model in ("sd21","sd15"):
                for arm in ("original","projected"):
                    pin(path.parent/f"{model}_{arm}.png",item["rows"][model][arm]["png"])
        items.append(item)
    return items


def main():
    run.inspect()
    cases = rebind.CASES
    run.publish(HERE/"rebind4.json",gather("rebind.py","rebind4",cases,True))
    run.publish(HERE/"binding_audit.json",dict(script=digest(Path(binding_audit.__file__)),
                projected=binding_audit.compare(),neutral=binding_audit.neutral()))
    run.publish(HERE/"projected_edits.json",gather("projected_edits.py","projection_edits",cases[1:],False))
    run.publish(HERE/"paired_reprompt.json",gather("paired_reprompt.py","paired_rp",cases[1:],True))


if __name__=="__main__":
    main()
