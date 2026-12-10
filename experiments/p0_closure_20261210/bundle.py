"""Build a minimal immutable deployment bundle from a committed git tree."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from .protocol import canonical, require

P0 = "experiments/p0_closure_20261210"
C = "experiments/gateC_confirm_20261203"
D = "experiments/gateD_dct128_20261208"
E = "experiments/gateE_sdxl_dct128"
CODE = (
    *(f"{P0}/{n}.py" for n in ("assets", "carrier", "ledger", "panel", "protocol",
                             "robustness", "run", "runtime", "track_a", "track_b", "inspect_run")),
    *(f"{C}/{n}" for n in ("gateC_core.py", "stageC1_confirm100_runner.py", "stageC2_pgd_pc.py",
                          "stageC1_frozen/cal50_frozen_thresholds.json", "stageC1_frozen/tripwire_appD_aux_fit.json",
                          "post_gateC_prep/native_baselines.py", "post_gateC_prep/sdxl_layout_check.py")),
    f"{D}/manifest.py", f"{D}/frozen/pc_disjoint_cal100.json",
    *(f"{E}/{n}.py" for n in ("assets", "carrier", "checkpoints", "cohorts", "protocol", "runtime")),
    "tools/repo_policy/policy.py", "scripts/defense/codeword_binding.py", "scripts/defense/run_published_imprint_full.py",
)


def build(checkout, commit, output):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=checkout)

    observed = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    require(observed == commit, "Use the full committed revision")
    require(output.is_absolute(), "Use an explicit absolute bundle path")
    files = {name: git("show", f"{commit}:{name}") for name in CODE}
    manifest = {"commit": commit, "files": {name: sha256(blob).hexdigest() for name, blob in files.items()}}
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as bundle:
        for name, blob in files.items():
            bundle.writestr(name, blob)
        bundle.writestr("source_manifest.json", canonical(manifest))
    return {"n_files": len(files), "bundle_sha256": sha256(output.read_bytes()).hexdigest(), "commit": commit}


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(Path.cwd(), args.commit, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
