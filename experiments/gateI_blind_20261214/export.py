"""Write human-readable scores and comparisons from the verified results."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        w = csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def export(doc, dest):
    low = json.loads((dest/"sensitivity.json").read_bytes())["code"]["code_perpendicular"]["low"]
    rows = []
    cut = doc["methods"]["full_Q"]["cut"]
    for r in doc["scores"]:
        a = r["amplitude"]
        eligible = bool(r["gate_h"] and 0<=a<=.003)
        reject = eligible and r["full_Q"] is not None and r["full_Q"]>cut
        rows.append(dict(panel=r["panel"], uid=r["uid"], condition=r["condition"],
                         gate_h_pass=r["gate_h"], window_eligible=eligible,
                         Q=r["full_Q"], threshold=cut, gate_i_pass=r["gate_h"] and not reject,
                         exploratory_V=r["code_perpendicular"],exploratory_lower_cut=low,
                         exploratory_stacked_pass=(r["gate_h"] and r["code_perpendicular"]>=low),
                         **{k:v for k,v in r.items() if k not in ("panel","uid","condition","gate_h","full_Q")}))
    table(dest/"scores.csv",rows)
    table(dest/"methods.csv",[dict(method=k,**v) for k,v in doc["methods"].items()])


if __name__=="__main__":
    export(json.loads((HERE/"results.json").read_bytes()),HERE)
