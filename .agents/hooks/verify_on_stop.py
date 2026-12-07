"""Antigravity Stop hook: auto-run repo policy lints & policy unit tests when worktree is dirty."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_FORCED_CONTINUATIONS = 2


def _run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, combined.strip()


def evaluate_stop_hook(payload: dict[str, Any], repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return {'decision': 'stop'} or {'decision': 'continue', 'reason': ...}."""
    reason = str(payload.get("terminationReason", "NO_TOOL_CALL"))
    if reason != "NO_TOOL_CALL":
        return {"decision": "stop"}

    exec_num = int(payload.get("executionNum") or 0)
    if bool(payload.get("continuationActive")) and exec_num >= MAX_FORCED_CONTINUATIONS:
        return {"decision": "stop"}

    rc_status, status_out = _run_cmd(["git", "status", "--porcelain"], repo_root)
    if rc_status != 0 or not status_out.strip():
        return {"decision": "stop"}

    failures: list[str] = []
    for label, cmd in (
        ("repo_policy.check --strict-docs", [sys.executable, "-m", "tools.repo_policy.check", "--strict-docs"]),
        ("unittest tests/", [sys.executable, "-m", "unittest", "discover", "-s", "tests"]),
    ):
        rc, out = _run_cmd(cmd, repo_root)
        if rc != 0:
            tail = "\n".join(out.splitlines()[-25:])
            failures.append(f"[{label} failed (exit {rc})]\n{tail}")

    if failures:
        return {
            "decision": "continue",
            "reason": (
                "Automated watermark2 Stop-hook verification failed on modified workspace files. "
                "Fix the violations below and re-verify before finishing:\n\n"
                + "\n\n".join(failures)
            ),
        }
    return {"decision": "stop"}


def main() -> int:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    result = evaluate_stop_hook(payload)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
