"""CLI entry point for watermark2 executable policy checks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .lint import run_all_lints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run watermark2 repository policy lints.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--strict-docs", action="store_true", help="Also run LINT-08 active doc hygiene checks.")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    findings = run_all_lints(args.repo_root.resolve(), strict_docs=args.strict_docs)
    if args.as_json:
        print(json.dumps({"ok": not findings, "findings": [asdict(f) for f in findings]}, indent=2))
    else:
        if not findings:
            mode = "strict-docs" if args.strict_docs else "core"
            print(f"REPO_POLICY_OK ({mode}, 0 findings)")
        else:
            for f in findings:
                print(f"[{f.rule_id}] {f.path}: {f.detail}")
            print(f"REPO_POLICY_FAILED ({len(findings)} findings)")
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
