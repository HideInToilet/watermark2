"""Command-line entry points for the SDXL P2-A freeze, execution and audit."""

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

from tools.repo_policy.policy import COMPUTE_POLICY

from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, file_sha256
from . import assets, carrier, cohorts
from .checkpoints import Checkpoints, entropy_file, publish_json, writer_lock
from .confirmation import audit_phase, phase_panel, scope_report
from .panel import Case, Panel, reference_observations, summarize_confirmation, summarize_null
from .protocol import (ARMS, BARE, BLOCK_SIZE, BLOCKS, CONFIRM_CORE, CONFIRM_IMPRINT, CORE_CONDITIONS,
                       IMPRINT_CONDITIONS, INNER_CHECKPOINT_MODES, KEY_NAMES, PREREGISTRATION,
                       PROTOCOL_SHA, REF_FIELD, SCRUB_CONDITIONS, SMOKE_UPDATES, SPLITS, finite,
                       read, require, require_sha, validate_calibration)


CONFIRM_PHASES = ("confirm", CONFIRM_CORE, CONFIRM_IMPRINT)
PIPELINE_SLOTS = (0, 1)


def code_fingerprint():
    here = Path(__file__).resolve().parent
    code = sorted(here.glob("*.py")) + [
        here.parent / "gateC_confirm_20261203" / file for file in (
            "gateC_core.py", "stageC2_pgd_pc.py", "post_gateC_prep/sdxl_layout_check.py",
            "post_gateC_prep/native_baselines.py")]
    code.extend((here.parent / "gateD_dct128_20261208/manifest.py",
                 here.parents[1] / "scripts/defense/codeword_binding.py",
                 here.parents[1] / "scripts/defense/run_published_imprint_full.py",
                 here.parents[1] / "tools/repo_policy/policy.py"))
    return {p.relative_to(here.parents[1]).as_posix(): file_sha256(p) for p in code}


def freeze_queue(args):
    queue = cohorts.freeze(args.val, args.train, args.images, args.gate_c, args.gate_c_protocol)
    digest = publish_json(args.queue, queue)
    return {"queue_sha256": digest, "protocol_sha256": PROTOCOL_SHA,
            "sizes": {name: len(rows) for name, rows in queue["cohorts"].items()},
            "exclusions": queue["exclusions"]}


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
    expected = {"generate": 22, "ddim50": 30, f"imprint{SMOKE_UPDATES}": 12, "sscd": 2, "dino": 2}
    for case in panel_rows:
        for arm in ARMS:
            for outcome in case["outcomes"][arm].values():
                outcome["reference_veto"] = outcome.get("reference_veto")
    failures = [outcome["failure"] for image in panel_rows for arm in ARMS
                for outcome in image["outcomes"][arm].values() if outcome.get("failure")]
    complete = {stage: len(group) for stage, group in stages.items()} == expected
    aggregates = {stage: {"n": len(group), "mean_seconds": sum(r["seconds"] for r in group) / len(group),
                         "peak_allocated_mib": max(r["allocated_mib"] for r in group),
                         "peak_reserved_mib": max(r["reserved_mib"] for r in group)} for stage, group in stages.items()}
    reference = {condition: {arm: reference_observations(arm, panel_rows, condition) for arm in REF_FIELD}
                 for condition in ("clean", *SCRUB_CONDITIONS)}
    direction = {}
    for condition in SCRUB_CONDITIONS:
        direction[condition] = {}
        for arm, field in REF_FIELD.items():
            pairs = [(before[field], after[field]) for before, after in
                     zip(reference["clean"][arm]["rows"], reference[condition][arm]["rows"])]
            deltas = [after - before for before, after in pairs if before is not None and after is not None]
            direction[condition][arm] = {"field": field, "n": len(pairs), "n_defined": len(deltas),
                                         "decreased": sum(delta < 0 for delta in deltas),
                                         "mean_delta": sum(deltas) / len(deltas) if deltas else None}
    disk = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    return {"status": "SMOKE_COMPLETE" if complete and not failures else "SMOKE_FAILED", "cases": panel_rows,
            "reference_field": reference, "scrub_reference_direction": direction, "expected_stage_counts": expected,
            "undefined": {"semantic_verdicts": "Smoke does not fit Appendix D weights or PC/semantic thresholds",
                          "reference": "Reference statistics require a detected sign-layer index"},
            "observed": {"wall_seconds_this_invocation": wall, "runtime_load_seconds": load_seconds,
                         "case_job_seconds": dict(jobs), "stages": aggregates,
                         "nonfinite_conditions": sum(f["kind"] == "nonfinite" for f in failures),
                         "oom_conditions": sum("out of memory" in f["message"].casefold() for f in failures),
                         "failed_conditions": len(failures), "disk_bytes": disk,
                         "release_and_sibling_png_bytes": release_bytes}}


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
        smoke_mode = args.smoke or getattr(args, "imprint_benchmark", None) is not None
        entropy, digests = entropy_file(root, smoke_mode)
        run = {"mode": "smoke" if smoke_mode else "production", "protocol_sha256": PROTOCOL_SHA,
               "queue_sha256": args.queue_sha, "asset_lock_sha256": args.asset_lock_sha,
               "dtype": args.dtype, "gpu": {k: v for k, v in gpu.items() if k != "preflight_used_mib"},
               "key_sha256": digests, "versions": versions, "upstream_sha256": upstream, "code": code_fingerprint()}
        if run_path.exists():
            parent = read(run_path)
            require(parent == run,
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
        pending_keys = {"smoke2"} if smoke_mode else {"cal24", "aux_appd_64"} if args.phase == "calibrate" else {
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
        if getattr(args, "imprint_benchmark", None) is not None:
            require(args.host == "196" and args.gpu == 0 and args.dtype == "bf16",
                    "The Imprint microbenchmark uses 196 GPU 0 and bf16")
            require((root / "smoke_summary.json").is_file() and
                    read(root / "smoke_summary.json")["status"] == "SMOKE_COMPLETE",
                    "The microbenchmark requires the successful smoke checkpoint")
            result = imprint_benchmark(panel, args.imprint_benchmark)
            publish_json(root / f"imprint5-{args.imprint_benchmark}.json", result)
        elif args.smoke:
            rows = panel.smoke()
            result = smoke_report(root, rows, time.perf_counter() - start, load_seconds)
            path = root / "smoke_summary.json"
            if not path.exists():
                publish_json(path, {**result, "run_sha256": run_sha})
        elif args.phase == "calibrate":
            cal = panel.calibrate(provenance)
            path = root / "calibration.json"
            if path.exists():
                require(read(path) == cal, "Frozen calibration differs from independently audited checkpoints")
            else:
                publish_json(path, cal)
            result = {"status": "CALIBRATION_FROZEN", "calibration_sha256": file_sha256(path),
                      "operating": cal["operating"], "operating_secondary": cal["operating_secondary"],
                      "pc": cal["pc"]}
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


def imprint_benchmark(panel, mode):
    source = panel.cohorts["smoke2"][0]
    case = Case("smoke2", source, panel.cohorts["smoke_covers2"][0])
    released, source_sha = panel.release(case, BARE)
    cover, cover_sha = panel.image(f"{case.prefix}/sibling", panel.identity(case), lambda:
                                   panel.runtime.generate(source["prompt"], source["sibling_seed"]))
    identities = {"arm": BARE, "uid": case.uid, "generation_seed": source["seed"],
                  "sibling_seed": source["sibling_seed"], "source_sha256": source_sha,
                  "cover_sha256": cover_sha, "dtype": "bf16", "steps": 5,
                  "inner_checkpointing": mode}
    try:
        images = panel.runtime.imprint(released, cover, 5, inner_ckpt=mode)
        require(set(images) == {4, 5}, "Missing benchmark snapshots")
        return {"status": "BENCHMARK_COMPLETE", **identities, "measured": panel.runtime.metrics[-1]}
    except (FloatingPointError, RuntimeError) as exc:
        return {"status": "BENCHMARK_FAILED", **identities, "error": str(exc),
                "oom": "out of memory" in str(exc).casefold(), "nonfinite": isinstance(exc, FloatingPointError)}


def pipeline_shard(args, queue, static, run, run_sha, entropy, stage, slot, payload):
    from .runtime import SDXLRuntime

    host = COMPUTE_POLICY.hosts["196"]
    os.environ["CUDA_VISIBLE_DEVICES"] = host.authorized_gpu_uuids[slot]
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.dont_write_bytecode = True
    root = args.output
    with (root / f"{stage}-gpu{slot}.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            gpu = assets.require_idle_gpu(host, slot)
            print(json.dumps({"status": "SHARD_STARTED", "stage": stage, "pid": os.getpid(), "gpu": gpu}),
                  flush=True)
            paths, variant, projection, _, _ = static
            names = {"aux": ("aux_appd_64",), "clean": ("cal24",),
                     "null": tuple(f"block_{b}" for b in range(BLOCKS)),
                     "core": (f"block_{2 * slot}", f"block_{2 * slot + 1}")}[stage]
            keys = {name: carrier.make_key(name, entropy[name]) for name in names}
            runtime = SDXLRuntime(paths, variant, args.dtype, assets.UPSTREAM)
            panel = Panel(queue, args.images, Checkpoints(root, run_sha), run["key_sha256"],
                          runtime=runtime, keys=keys, projection=projection)
            if stage == "aux":
                pc = panel.pc_calibration(slot)
                draft, release = panel.appd_pairs(slot)
                counts = {"aux_pc_100": len(pc[next(iter(pc))]), "aux_appd_64": min(len(draft), len(release))}
            elif stage == "clean":
                clean = panel.clean_calibration(payload, slot)
                counts = {arm: len(rows) for arm, rows in clean.items()}
            else:
                calibration, calibration_sha = payload
                if stage == "null":
                    counts = {"null200": len(panel.null(calibration, calibration_sha, shard=slot))}
                else:
                    worker = phase_panel(root, run, run_sha, calibration_sha, run["code"], queue,
                                         CONFIRM_CORE, images=args.images, runtime=runtime,
                                         keys=keys, projection=projection)
                    counts = {f"block_{b}": len(worker.confirm(b, calibration, calibration_sha, phase=CONFIRM_CORE))
                              for b in range(2 * slot, 2 * slot + 2)}
            publish_json(root / f"{stage}-gpu{slot}.json",
                         {"status": "SHARD_COMPLETE", "stage": stage, "counts": counts,
                          "pid": os.getpid(), "gpu": gpu, "run_sha256": run_sha})
        except Exception:
            import traceback
            traceback.print_exc()
            raise


def run_pipeline_stage(args, queue, static, run, run_sha, entropy, stage, expected, payload=None):
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=pipeline_shard, name=f"gateE-{stage}-gpu{slot}",
                            args=(args, queue, static, run, run_sha, entropy, stage, slot, payload))
                for slot in PIPELINE_SLOTS]
    started = []
    try:
        for proc in children:
            proc.start()
            started.append(proc)
        print(json.dumps({"stage": stage, "pids": [proc.pid for proc in started]}), flush=True)
    finally:
        for proc in started:
            proc.join()
    require(all(proc.exitcode == 0 for proc in children),
            f"{stage} shard exit codes: {[proc.exitcode for proc in children]}")
    for slot, counts in enumerate(expected):
        data = read(args.output / f"{stage}-gpu{slot}.json")
        require(data["status"] == "SHARD_COMPLETE" and data["stage"] == stage and
                data["pid"] == children[slot].pid and data["run_sha256"] == run_sha and
                data["gpu"]["slot"] == slot and data["counts"] == counts,
                f"Incomplete or foreign {stage} shard on GPU {slot}")


def check_pipeline_slots(host):
    original = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        devices = []
        for slot in PIPELINE_SLOTS:
            os.environ["CUDA_VISIBLE_DEVICES"] = host.authorized_gpu_uuids[slot]
            devices.append(assets.require_idle_gpu(host, slot))
        return devices
    finally:
        if original is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = original


def pipeline(args):
    host = COMPUTE_POLICY.hosts["196"]
    root = args.output = assets.output_path(args.output, host)
    done, failed = (root / name for name in ("GATE_E_CORE_DONE", "GATE_E_CORE_FAILED"))
    with writer_lock(root):
        require(not any(p.name != ".writer.lock" for p in root.iterdir()), "Pipeline requires a fresh output root")
        stage = "preflight"
        try:
            gpus = check_pipeline_slots(host)
            smoke = cohorts.pinned_read(args.smoke_summary, args.smoke_summary_sha, "GPU 0 smoke summary")
            smoke_run = cohorts.pinned_read(args.smoke_summary.with_name("run.json"), smoke["run_sha256"], "smoke run")
            code = code_fingerprint()
            require(smoke["status"] == "SMOKE_COMPLETE" and smoke_run["mode"] == "smoke"
                    and smoke_run["queue_sha256"] == args.queue_sha and smoke_run["asset_lock_sha256"] == args.asset_lock_sha
                    and smoke_run["code"] == code and smoke_run["dtype"] == args.dtype
                    and smoke_run["gpu"]["uuid"] == gpus[0]["uuid"], "Smoke custody differs from this pipeline")
            queue = load_queue(args, check_images=True)
            static = static_preflight(args)
            entropy, digests = entropy_file(root, False)
            run = {"mode": "production", "protocol_sha256": PROTOCOL_SHA, "queue_sha256": args.queue_sha,
                   "asset_lock_sha256": args.asset_lock_sha, "dtype": args.dtype,
                   "gpus": [{k: v for k, v in gpu.items() if k != "preflight_used_mib"} for gpu in gpus],
                   "key_sha256": digests, "versions": static[3], "upstream_sha256": static[4], "code": code,
                   "smoke_summary_sha256": args.smoke_summary_sha}
            run_sha = publish_json(root / "run.json", run)
            panel = Panel(queue, None, Checkpoints(root, run_sha), digests)

            def launch(stage, counts, payload=None):
                run_pipeline_stage(args, queue, static, run, run_sha, entropy, stage, counts, payload)

            stage = "aux"
            launch(stage, [{"aux_pc_100": 50, "aux_appd_64": 32}] * 2)
            stage = "fit"
            panel.pc_calibration()
            weights = panel.appd_weights()
            stage = "clean"
            launch(stage, [{arm: 12 for arm in ARMS}] * 2, weights)
            stage = "calibration"
            cal = panel.calibrate({"run_sha256": run_sha, "protocol_sha256": PROTOCOL_SHA})
            args.calibration_sha = publish_json(root / "calibration.json", cal)
            publish_json(root / "matched92.json",
                         {"status": "MATCHED92_VERIFIED", "calibration_sha256": args.calibration_sha,
                          "n": cal["n"], "operating": cal["operating"], "accounting": cal["accounting"]})

            stage = "null"
            custody = cal, args.calibration_sha
            launch(stage, [{"null200": 100}] * 2, custody)
            null = summarize_null(panel.null(*custody), queue["cohorts"]["null200"])
            publish_json(root / "null200_summary.json", null)
            require(null["accounting"]["failed"] == 0, "Null-200 contains failed observations")

            stage = "core"
            launch(stage, [{f"block_{b}": BLOCK_SIZE for b in range(lo, lo + 2)} for lo in (0, 2)], custody)
            stage = "audit"
            args.run_sha, args.phase = run_sha, CONFIRM_CORE
            args.null_summary = args.null_summary_sha = args.imprint_per_block = args.imprint_inner_ckpt = None
            report = audit(args)
            summary_sha = publish_json(root / "gateE_core_summary.json", report)
            require(all(row["failed"] == 0 for condition in report["confirm_core"]["conditions"].values()
                        for row in condition["rates"].values()), "Core contains failed observations")
            result = {"status": "GATE_E_CORE_DONE", "summary_sha256": summary_sha,
                      "run_sha256": run_sha, "calibration_sha256": args.calibration_sha}
            publish_json(done, result)
            return result
        except (Exception, KeyboardInterrupt) as exc:
            require(not done.exists(), "Terminal pipeline marker is already present")
            publish_json(failed, {"status": "GATE_E_CORE_FAILED", "stage": stage, "error": str(exc)})
            raise


def audit(args):
    queue = load_queue(args, check_images=False)
    root = args.output.resolve()
    run = cohorts.pinned_read(root / "run.json", args.run_sha, "SDXL run")
    code = code_fingerprint()
    require(run["mode"] == "production" and run["protocol_sha256"] == PROTOCOL_SHA and
            run["queue_sha256"] == args.queue_sha and run["code"] == code,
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
              "null200": null_evidence(panel, args, run, calibration, complete=full or "gpus" in run),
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
    pipeline_cli = sub.add_parser("pipeline", help="Run the complete non-Imprint panel on 196 GPUs 0 and 1")
    review = sub.add_parser("audit", help="Audit complete checkpoints offline without keys or models")
    for parser in (preflight, run, review, pipeline_cli):
        parser.add_argument("--queue", required=True, type=Path)
        parser.add_argument("--queue-sha", required=True)
    for parser in (preflight, run, pipeline_cli):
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
    pipeline_cli.add_argument("--output", type=Path, required=True)
    pipeline_cli.add_argument("--smoke-summary", type=Path, required=True)
    pipeline_cli.add_argument("--smoke-summary-sha", required=True)
    pipeline_cli.set_defaults(dtype="bf16")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--imprint-benchmark", choices=INNER_CHECKPOINT_MODES)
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
            queue = load_queue(args, check_images=True)
            _, _, _, versions, published = static_preflight(args)
            result = {"status": "ASSETS_VERIFIED", "queue_sha256": args.queue_sha,
                      "asset_lock_sha256": args.asset_lock_sha, "exclusions": queue["exclusions"],
                      "versions": versions, "upstream_sha256": published}
        elif args.command == "pipeline":
            result = pipeline(args)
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
    return 2 if result.get("status") in {"SMOKE_FAILED", "BENCHMARK_FAILED"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
