"""Shared offline verification entry point for CI and the Stop hook."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ("tests", "experiments/gateC_confirm_20261203/tests")


def checks(full=False):
    yield "repo_policy.check --strict-docs", [sys.executable, "-m", "tools.repo_policy.check", "--strict-docs"]
    suites = list(REQUIRED)
    if full:
        suites.extend(sorted(p.relative_to(ROOT).as_posix() for p in (ROOT/"experiments").glob("*/tests")
                             if p.is_dir() and p.relative_to(ROOT).as_posix() not in REQUIRED))
        suites.append("scripts/defense")
    for folder in suites:
        yield folder, [sys.executable, "-m", "unittest", "discover", "-s", folder, "-p", "test*.py"]


def main():
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    failed = []
    for name, command in checks(full=True):
        print(name, flush=True)
        if subprocess.run(command, cwd=ROOT, env=env).returncode:
            failed.append(name)
    if failed:
        raise SystemExit("Failed checks " + ", ".join(failed))


if __name__ == "__main__":
    main()
