"""Command-line entry points for the SDXL P2-A freeze, execution and audit."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.repo_policy.policy import COMPUTE_POLICY

from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, file_sha256
from . import assets, carrier, cohorts
from .checkpoints import Checkpoints, entropy_file, publish_json, writer_lock
from .confirmation import audit_phase, phase_panel, scope_report, supports_parent_code
from .panel import Panel, summarize_confirmation, summarize_null
from .protocol import (BLOCK_SIZE, BLOCKS, CONDITIONS, CONFIRM_CORE, CONFIRM_IMPRINT, CORE_CONDITIONS,
                       IMPRINT_CONDITIONS, IMPRINT_UPDATES, INNER_CHECKPOINT_MODES, KEY_NAMES,
                       PREREGISTRATION, PROTOCOL_SHA, SMOKE_UPDATES, SPLITS, finite, read, require,
                       require_sha, validate_calibration)


CONFIRM_PHASES = ("confirm", CONFIRM_CORE, CONFIRM_IMPRINT)


def code_fingerprint():
    here = Path(__file__).resolve().parent
    code = sorted(here.glob("*.py")) + [
        here.parent / "gateC_confirm_20261203" / file for file in (
            "gateC_core.py", "stageC2_pgd_pc.py", "post_gateC_prep/sdxl_layout_check.py",
            "post_gateC_prep/native_baselines.py")]
    code.extend((here.parent / "gateD_dct128_20261208/manifest.py",
                 here.parents[1] / "scripts/defense/run_published_imprint_full.py",
                 here.parents[1] / "tools/repo_policy/policy.py"))
    return {p.relative_to(here.parents[1]).as_posix(): file_sha256(p) for p in code}


def freeze_queue(args):
    queue = cohorts.freeze(args.val, args.train, args.images, args.gate_c, args.gate_c_protocol)
    digest = publish_json(args.queue, queue)
    return {"queue_sha256": digest, "protocol_sha256": PROTOCOL_SHA,
            "sizes": {name: len(rows) for name, rows in queue["cohorts"].items()}}


def load_queue(args, *, check_images):
    queue = cohorts.pinned_read(args.queue, args.queue_sha, "SDXL queue")
    cohorts.validate(queue, args.images if check_images else None)
    return queue


def static_preflight(args):
    paths, variant, projection, versions = assets.check_assets(args.asset_lock, args.asset_lock_sha)
    upstream_hashes = assets.verify_published_source(assets.UPSTREAM)
    require(carrier.core.HAS_PRC_DEPS, "The pinned Python cannot import galois and ldpc")
    return paths, variant, projection, versions, upstream_hashes


def load_calibration(root, expected_sha, run_sha):
    calibration = cohorts.pinned_read(root / "calibration.json", expected_sha, "SDXL calibration")
    validate_calibration(calibration, {"run_sha256": run_sha, "protocol_sha256": PROTOCOL_SHA})
    return calibration


def rebuild_calibration(panel, calibration, run_sha):
    rebuilt = panel.calibrate({"run_sha256": run_sha, "protocol_sha256": PROTOCOL_SHA})
    require(rebuilt == calibration, "Calibration ledger does not reproduce frozen thresholds")


def null_evidence(panel, args, run, calibration, *, complete):
    summary = args.null_summary
    rows = panel.null(calibration, args.calibration_sha, allow_incomplete=not (complete or summary))
    if len(rows) != SPLITS["null200"]:
        status = "INCOMPLETE" if rows else "NOT_REQUESTED"
        return {"status": status, "observed_images": len(rows)}
    fpr = summarize_null(rows, panel.cohorts["null200"])
    if summary is not None:
        old = cohorts.pinned_read(summary, args.null_summary_sha, "SDXL Null-200 summary")
        gpu = old["gpu"]
        used = gpu["preflight_used_mib"]
        require(type(used) is int and 0 <= used <= 50, "Invalid Null-200 GPU preflight")
        expected = {"status": "NULL_COMPLETE", "fpr": fpr, "run_sha256": panel.store.run_sha,
                    "gpu": {**run["gpu"], "preflight_used_mib": used}, "versions": run["versions"]}
        require(config_sha256(old) == config_sha256(expected), "Null-200 summary differs from checkpoints")
    return fpr


def smoke_report(root, panel_rows, wall, load_seconds):
    stages = defaultdict(list)
    jobs = defaultdict(float)
    release_bytes = 0
    for path in (root / "jobs" / "smoke2").rglob("*.json"):
        metrics = read(path)["data"]["metrics"]
        uid = path.relative_to(root / "jobs" / "smoke2").parts[0]
        require(finite(metrics["seconds"]) and metrics["seconds"] >= 0, "Invalid smoke timing")
        jobs[uid] += metrics["seconds"]
        for item in metrics["stages"]:
            stages[item["stage"]].append(item)
        png = path.with_suffix(".png")
        if png.is_file():
            release_bytes += png.stat().st_size
    expected = {"generate": 10, "ddim50": 18, f"imprint{SMOKE_UPDATES}": 12, "sscd": 2, "dino": 2}
    require({stage: len(group) for stage, group in stages.items()} == expected,
            "Incomplete smoke timing and finite-value observations")
    aggregates = {stage: {"n": len(group), "mean_seconds": sum(r["seconds"] for r in group) / len(group),
                         "peak_allocated_mib": max(r["allocated_mib"] for r in group),
                         "peak_reserved_mib": max(r["reserved_mib"] for r in group)} for stage, group in stages.items()}
    mean = {name: row["mean_seconds"] for name, row in aggregates.items()}
    g, d, ip = mean["generate"], mean["ddim50"], mean[f"imprint{SMOKE_UPDATES}"]
    pc = .2 * g + 2 * max(mean["dino"], mean["sscd"])
    cal = 24 * (4 * g + 3 * d + 2 * pc) + 24 * (2 * g + 2 * pc)
    confirm = 32 * (5 * g + 3 * (len(CONDITIONS) * (d + pc) + 2 * ip * (IMPRINT_UPDATES[-1] / SMOKE_UPDATES)
                    + d + 1.06 * g))
    null = 200 * (d + 2 * pc)
    disk = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return {"status": "SMOKE_COMPLETE", "cases": panel_rows,
            "observed": {"wall_seconds_this_invocation": wall, "runtime_load_seconds": load_seconds,
                         "case_job_seconds": dict(jobs), "stages": aggregates,
                         "nonfinite_cases": 0, "disk_bytes": disk, "release_and_sibling_png_bytes": release_bytes},
            "extrapolated": {"cal24_and_aux24_seconds": cal, "confirm32_seconds": confirm, "null200_seconds": null,
                             "total_seconds": cal + confirm + null + load_seconds,
                             "retained_png_bytes": int(release_bytes * (24 * 3 + 24 * 2 + 32 * 4) / 8),
                             "basis": "Linear Imprint update scaling, generation/DDIM proxies for PC, Regen06 and Reprompt; "
                                      "excludes queue staging, key generation, verification CPU and log overhead"}}


def execute(args):
    start = time.perf_counter()
    host = COMPUTE_POLICY.hosts[args.host]
    assets.require_idle_gpu(host, args.gpu)
    root = assets.output_path(args.output, host)
    queue = load_queue(args, check_images=True)
    paths, variant, projection, versions, upstream = static_preflight(args)
    from .runtime import SDXLRuntime

    with writer_lock(root):
        gpu = assets.require_idle_gpu(host, args.gpu)
        run_path = root / "run.json"
        confirming = args.phase in CONFIRM_PHASES
        if confirming or args.phase == "null":
            require(run_path.is_file() and args.calibration_sha is not None,
                    "Confirmation and Null-200 require an existing run and the frozen calibration SHA-256")
            calibration = load_calibration(root, args.calibration_sha, file_sha256(run_path))
        else:
            calibration = None
        entropy, digests = entropy_file(root, args.smoke)
        run = {"mode": "smoke" if args.smoke else "production", "protocol_sha256": PROTOCOL_SHA,
               "queue_sha256": args.queue_sha, "asset_lock_sha256": args.asset_lock_sha,
               "dtype": args.dtype, "gpu": {k: v for k, v in gpu.items() if k != "preflight_used_mib"},
               "key_sha256": digests, "versions": versions, "upstream_sha256": upstream, "code": code_fingerprint()}
        if run_path.exists():
            parent = read(run_path)
            require(parent == run or (confirming and supports_parent_code(parent["code"], run["code"])
                    and parent == {**run, "code": parent["code"]}),
                    "Run provenance changed. Use the original queue, assets, code and key material")
        else:
            publish_json(run_path, run)
            parent = run
        run_sha = file_sha256(run_path)
        provenance = {"run_sha256": run_sha, "protocol_sha256": PROTOCOL_SHA}
        require(not args.smoke or args.phase is None, "Smoke mode cannot perform production calculations")
        if confirming:
            source = Panel(queue, None, Checkpoints(root, run_sha), digests)
            rebuild_calibration(source, calibration, run_sha)
            null_evidence(source, args, parent, calibration, complete=False)
        pending_keys = {"smoke2"} if args.smoke else {"cal24", "aux_pc_24"} if args.phase == "calibrate" else {
            f"block_{n}" for n in (range(BLOCKS) if args.block is None else (args.block,))}
        keys = {name: carrier.make_key(name, entropy[name]) for name in sorted(pending_keys)}
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        sys.dont_write_bytecode = True
        assets.require_idle_gpu(host, args.gpu)
        loaded_at = time.perf_counter()
        runtime = SDXLRuntime(paths, variant, args.dtype, assets.UPSTREAM)
        load_seconds = time.perf_counter() - loaded_at
        panel = Panel(queue, args.images, Checkpoints(root, run_sha), digests, runtime=runtime,
                      keys=keys, projection=projection)
        if args.smoke:
            rows = panel.smoke()
            result = smoke_report(root, rows, time.perf_counter() - start, load_seconds)
        elif args.phase == "calibrate":
            cal = panel.calibrate(provenance)
            path = root / "calibration.json"
            if path.exists():
                require(read(path) == cal, "Frozen calibration differs from independently audited checkpoints")
            else:
                publish_json(path, cal)
            result = {"status": "CALIBRATION_FROZEN", "calibration_sha256": file_sha256(path),
                      "operating": cal["operating"], "pc": cal["pc"]}
        elif args.phase == "null":
            result = {"status": "NULL_COMPLETE", "fpr": summarize_null(panel.null(calibration, args.calibration_sha),
                                                                       panel.cohorts["null200"])}
        else:
            stamps = range(BLOCKS) if args.block is None else (args.block,)
            requested = (CONFIRM_CORE, CONFIRM_IMPRINT) if args.phase == "confirm" else (args.phase,)
            phases = {}
            mode = args.imprint_inner_ckpt or "on"
            for phase in requested:
                per_block = (args.imprint_per_block or BLOCK_SIZE) if phase == CONFIRM_IMPRINT else BLOCK_SIZE
                worker = phase_panel(root, parent, run_sha, args.calibration_sha, run["code"], queue, phase,
                                     mode=mode, images=args.images, runtime=runtime, keys=keys, projection=projection)
                counts = {block: len(worker.confirm(block, calibration, args.calibration_sha, phase=phase,
                                  per_block=per_block, imprint_inner_ckpt=mode)) for block in stamps}
                phases[phase] = {"rows_per_block": counts, "phase_sha256": worker.store.run_sha}
                if phase == CONFIRM_IMPRINT:
                    phases[phase].update(imprint_per_block=per_block, imprint_inner_ckpt=mode)
            result = {"status": "BLOCKS_COMPLETE", "rows_per_block": next(iter(phases.values()))["rows_per_block"],
                      "phases": phases}
        return {**result, "run_sha256": run_sha, "gpu": gpu, "versions": versions}


def audit(args):
    queue = load_queue(args, check_images=False)
    root = args.output.resolve()
    run = cohorts.pinned_read(root / "run.json", args.run_sha, "SDXL run")
    code = code_fingerprint()
    require(run["mode"] == "production" and run["protocol_sha256"] == PROTOCOL_SHA and
            run["queue_sha256"] == args.queue_sha and supports_parent_code(run["code"], code),
            "Foreign SDXL production run")
    require_sha(run["asset_lock_sha256"], "asset lock")
    digests = run["key_sha256"]
    require(set(digests) == set(KEY_NAMES) - {"smoke2"} and len(set(digests.values())) == len(digests),
            "Missing or repeated production keys")
    for value in digests.values():
        require_sha(value, "key")
    calibration = load_calibration(root, args.calibration_sha, args.run_sha)
    panel = Panel(queue, None, Checkpoints(root, args.run_sha), digests)
    rebuild_calibration(panel, calibration, args.run_sha)
    full = args.phase not in (CONFIRM_CORE, CONFIRM_IMPRINT)
    result = {"status": "AUDIT_PASSED", "run_sha256": args.run_sha, "calibration_sha256": args.calibration_sha,
              "null200": null_evidence(panel, args, run, calibration, complete=full),
              "confirm_core": {"status": "NOT_REQUESTED"}, "confirm_imprint": {"status": "NOT_REQUESTED"}}
    if full and args.imprint_per_block is None and args.imprint_inner_ckpt is None and not (
            root / "confirmation").exists():
        blocks = [panel.confirm(block, calibration, args.calibration_sha) for block in range(BLOCKS)]
        summary = summarize_confirmation(blocks, queue["confirm_blocks"], digests)
        result["confirm32"] = summary
        result["confirm_core"] = scope_report({k: summary[k] for k in CORE_CONDITIONS}, BLOCK_SIZE)
        result["confirm_imprint"] = scope_report({k: summary[k] for k in IMPRINT_CONDITIONS}, BLOCK_SIZE, mode="on")
        return result

    per_block = args.imprint_per_block or BLOCK_SIZE
    mode = args.imprint_inner_ckpt or "on"
    if full or args.phase == CONFIRM_CORE:
        worker = phase_panel(root, run, args.run_sha, args.calibration_sha, code, queue, CONFIRM_CORE)
        result["confirm_core"] = audit_phase(worker, queue, calibration, args.calibration_sha, CONFIRM_CORE,
                                             BLOCK_SIZE, "on")
    if full or args.phase == CONFIRM_IMPRINT:
        worker = phase_panel(root, run, args.run_sha, args.calibration_sha, code, queue, CONFIRM_IMPRINT, mode=mode)
        result["confirm_imprint"] = audit_phase(worker, queue, calibration, args.calibration_sha,
                                                CONFIRM_IMPRINT, per_block, mode)
    if full and per_block == BLOCK_SIZE:
        result["confirm32"] = {**result["confirm_core"]["conditions"], **result["confirm_imprint"]["conditions"]}
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("protocol", help="Print the frozen offline design and SHA-256")
    freeze = sub.add_parser("freeze", help="Freeze independent rows from the pinned COCO/Gate C/D inputs")
    for name in ("val", "train", "images", "gate-c", "gate-c-protocol", "queue"):
        freeze.add_argument(f"--{name}", type=Path, required=True)
    preflight = sub.add_parser("preflight", help="Verify assets and queue without inference or writes")
    run = sub.add_parser("run", help="Execute an authorized SDXL phase on a single GPU")
    review = sub.add_parser("audit", help="Audit complete checkpoints offline without keys or models")
    for parser in (preflight, run, review):
        parser.add_argument("--queue", required=True, type=Path)
        parser.add_argument("--queue-sha", required=True)
    for parser in (preflight, run):
        parser.add_argument("--images", type=Path, required=True)
        parser.add_argument("--asset-lock", type=Path, required=True)
        parser.add_argument("--asset-lock-sha", required=True)
    for parser in (run, review):
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--calibration-sha", required=parser is review)
        parser.add_argument("--imprint-per-block", type=int, choices=range(1, BLOCK_SIZE + 1),
                            help="Use the first k frozen rows per key block (default: 8)")
        parser.add_argument("--imprint-inner-ckpt", choices=INNER_CHECKPOINT_MODES,
                            help="UNet inner gradient checkpoint mode for Imprint (default: on)")
        parser.add_argument("--null-summary", type=Path, help="Compare a pinned legacy Null-200 JSON summary")
        parser.add_argument("--null-summary-sha")
    review.add_argument("--run-sha", required=True)
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--phase", choices=("calibrate", *CONFIRM_PHASES, "null"))
    review.add_argument("--phase", choices=CONFIRM_PHASES, help="Audit one confirmation phase or the full panel")
    run.add_argument("--block", type=int, choices=range(BLOCKS))
    run.add_argument("--host", choices=tuple(COMPUTE_POLICY.hosts), default="249")
    run.add_argument("--gpu", type=int, required=True, help="Authorized physical GPU index for --host")
    run.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    args = cli.parse_args(argv)
    try:
        if args.command == "protocol":
            result = {"sha256": PROTOCOL_SHA, **PREREGISTRATION}
        elif args.command == "freeze":
            result = freeze_queue(args)
        elif args.command == "preflight":
            load_queue(args, check_images=True)
            _, _, _, versions, published = static_preflight(args)
            result = {"status": "ASSETS_VERIFIED", "versions": versions, "upstream_sha256": published}
        elif args.command == "audit":
            require(args.phase != CONFIRM_CORE or (args.imprint_per_block is None and args.imprint_inner_ckpt is None),
                    "Use Imprint options with an Imprint audit")
            require((args.null_summary is None) == (args.null_summary_sha is None),
                    "Provide both --null-summary and --null-summary-sha")
            result = audit(args)
        else:
            require(args.block is None or args.phase in CONFIRM_PHASES, "Use --block only for confirmation")
            require(args.imprint_per_block is None or args.phase == CONFIRM_IMPRINT,
                    "Use --imprint-per-block with --phase confirm-imprint")
            require(args.imprint_inner_ckpt is None or args.phase in ("confirm", CONFIRM_IMPRINT),
                    "Use --imprint-inner-ckpt with an Imprint phase")
            require((args.null_summary is None) == (args.null_summary_sha is None) and
                    (args.null_summary is None or args.phase in CONFIRM_PHASES),
                    "Provide both Null-200 summary options with a confirmation phase")
            result = execute(args)
    except (OSError, RuntimeError, FloatingPointError, ValueError, KeyError, TypeError, ImportError,
            subprocess.SubprocessError) as error:
        print(json.dumps({"status": "BLOCKED", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
