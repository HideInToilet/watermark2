"""Cross-check the three SDXL arms directly from frozen scores using only the standard library."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import sys

BARE, APPD, DCT = ARMS = ("sdxl_bare_gspp", "sdxl_tripwire_appD", "sdxl_dct_tail_128")
REASONS = ("no_sign", "reference", "no_score", "semantic", "pc", "accepted")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Digest differs for {path.name}")
    return json.loads(data)


def reason(arm, stats, cal):
    if stats["index_hat"] is None:
        return "no_sign"
    if arm == BARE:
        return "accepted"
    if stats["Z1_shell" if arm == DCT else "Z1_all"] < 5:
        return "reference"
    if stats["score"] is None:
        return "no_score"
    if stats["score"] < cal["operating"][arm]["threshold"]:
        return "semantic"
    if any(stats["drift"][field] > cut for field, cut in cal["pc"][arm].items()):
        return "pc"
    return "accepted"


def verify_counts(rows, ref):
    sizes = Counter(rows)
    require(len(rows) == ref["n"] and ref["failed"] == ref["nonfinite"] == 0 and
            sizes["accepted"] == ref["accepted"] == ref["verdicts"]["Watermarked"] and
            sizes["accepted"] + sizes["pc"] == ref["pre_pc_accept"] and
            sizes["reference"] == ref["reference_veto"] and
            sizes["no_score"] == ref["verdicts"]["Unverified"] and
            sizes["no_sign"] == ref["verdicts"]["Unwatermarked"] and
            sizes["reference"] + sizes["semantic"] + sizes["pc"] == ref["verdicts"]["Forged"],
            "Decision decomposition disagrees with the frozen verifier")


def audit(root):
    done = json.loads((root / "GATE_E_CORE_DONE").read_bytes())
    require(done["status"] == "GATE_E_CORE_DONE", "Core incomplete")
    report = read(root / "gateE_core_summary.json", done["summary_sha256"])
    cal = read(root / "calibration.json", done["calibration_sha256"])
    core = report["confirm_core"]
    require(report["status"] == "AUDIT_PASSED" and report["run_sha256"] == done["run_sha256"] and
            report["calibration_sha256"] == done["calibration_sha256"] and
            core["rows_per_block"] == [8, 8, 8, 8] and len(core["conditions"]) == 10, "Unexpected matrix")
    base = root / "confirmation/confirm-core"
    phase = read(base / "phase.json", core["phase_sha256"])
    require(phase["phase"] == "confirm-core" and phase["run_sha256"] == done["run_sha256"] and
            set(core["conditions"]) == set(phase["conditions"]), "Unexpected phase")
    pairs = [(b, path) for b in range(4) for path in sorted((base / "jobs" / f"block_{b}").iterdir())]
    require(len({int(path.name) for _, path in pairs}) == len(pairs) == 32 and
            Counter(b for b, _ in pairs) == {b: 8 for b in range(4)}, "Unpaired rows")
    output = {}
    for condition, aggregate in core["conditions"].items():
        outcomes = {}
        output[condition] = {}
        for arm in ARMS:
            rows = []
            for block, path in pairs:
                record = json.loads((path / arm / (condition + ".json")).read_bytes())
                identity = record["identity"]
                digest = sha256(json.dumps(record["data"], sort_keys=True, allow_nan=False).encode()).hexdigest()
                require(identity["arm"] == arm and identity["source"]["uid"] == int(path.name)
                        and identity["key_name"] == f"block_{block}" and identity["smoke"] is False
                        and identity["calibration_sha256"] == done["calibration_sha256"]
                        and record["run_sha256"] == core["phase_sha256"] and digest == record["data_sha256"],
                        "Checkpoint mismatch")
                rows.append(reason(arm, record["data"]["outcome"]["stats"], cal))
            ref = aggregate["rates"][arm]
            verify_counts(rows, ref)
            for block in range(4):
                verify_counts(rows[8*block:8*(block+1)], ref["by_block"][block])
            output[condition][arm] = {k: rows.count(k) for k in REASONS}
            outcomes[arm] = [r == "accepted" for r in rows]
        for key, comparison in aggregate["paired"].items():
            left, right = key.split("_minus_")
            a = sum(x and not y for x, y in zip(outcomes[left], outcomes[right]))
            b = sum(y and not x for x, y in zip(outcomes[left], outcomes[right]))
            p = min(1, 2*sum(math.comb(a+b, j) for j in range(min(a, b)+1)) / 2**(a+b))
            require((a, b) == (comparison["left_only"], comparison["right_only"]) and
                    math.isclose(p, comparison["exact_mcnemar_p"], abs_tol=1e-12),
                    f"Paired test disagrees at {condition}/{key}")
    return {"source_sha256": done["summary_sha256"], "conditions": output}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, sort_keys=True))
