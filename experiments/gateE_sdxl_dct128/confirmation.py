"""Production confirmation lineage and phase-specific audit reports."""

from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, file_sha256
from .checkpoints import Checkpoints, publish_json
from .panel import Panel, summarize_confirmation
from .protocol import (ARMS, BLOCK_SIZE, BLOCKS, CONFIRM_CORE, CONFIRM_IMPRINT, CORE_CONDITIONS,
                       IMPRINT_CONDITIONS, IMPRINT_STRATA, IMPRINT_UPDATES, INNER_CHECKPOINT_MODES, PROTOCOL_SHA,
                       STEPS, read, require)


def phase_store(root, name, lineage, *, create):
    directory = root / "confirmation" / name
    path = directory / "phase.json"
    require(path.resolve() == path.absolute(), f"Linked confirmation lineage {path}")
    if not path.is_file():
        require(create and (not (directory / "jobs").exists() or path.is_file()),
                f"Missing confirmation lineage {name}")
        try:
            publish_json(path, lineage)
        except FileExistsError:
            # Each shard publishes the same immutable lineage before writing its own rows.
            pass
    require(config_sha256(read(path)) == config_sha256(lineage), f"Confirmation lineage changed for {name}")
    return Checkpoints(directory, file_sha256(path))


def phase_panel(root, run, run_sha, calibration_sha, code, queue, phase, *, mode="on",
                images=None, runtime=None, keys=None, projection=None):
    require(phase in (CONFIRM_CORE, CONFIRM_IMPRINT) and mode in INNER_CHECKPOINT_MODES,
            "Invalid confirmation phase configuration")
    create = runtime is not None
    parent = {"schema": 1, "run_sha256": run_sha, "calibration_sha256": calibration_sha,
              "protocol_sha256": PROTOCOL_SHA, "queue_sha256": run["queue_sha256"],
              "asset_lock_sha256": run["asset_lock_sha256"], "code": code}
    inputs = phase_store(root, "inputs", {**parent, "phase": "inputs"}, create=create)
    config = {"phase": phase, "arms": list(ARMS), "ddim_steps": STEPS,
              "blocks": BLOCKS, "block_size": BLOCK_SIZE, "inputs_sha256": inputs.run_sha}
    if phase == CONFIRM_IMPRINT:
        name = f"{phase}-{mode}"
        config.update(conditions=list(IMPRINT_CONDITIONS), selection="first-k-per-block",
                      inner_checkpointing=mode, updates=list(IMPRINT_UPDATES))
    else:
        name = phase
        config.update(conditions=list(CORE_CONDITIONS), selection="all-block-rows")
    store = phase_store(root, name, {**parent, **config}, create=create)
    return Panel(queue, images, store, run["key_sha256"], runtime=runtime, keys=keys, projection=projection,
                 inputs=inputs)


def scope_report(conditions, per_block, *, mode=None, lineage_sha=None):
    report = {"status": "COMPLETE", "n_images": BLOCKS * per_block,
              "rows_per_block": [per_block] * BLOCKS, "conditions": conditions,
              "paired_inference": {"primary_interval": "key-block bootstrap",
                                   "sample_test": "exact McNemar",
                                   "block_sign_test": "descriptive", "block_sign_min_two_sided_p": .125}}
    if mode is not None:
        report.update(imprint_per_block=per_block, imprint_inner_ckpt=mode)
    if lineage_sha is not None:
        report["phase_sha256"] = lineage_sha
    return report


def audit_phase(worker, queue, calibration, calibration_sha, phase, per_block, mode):
    stages = CORE_CONDITIONS if phase == CONFIRM_CORE else IMPRINT_STRATA
    expected_paths = set()
    for block in queue["confirm_blocks"]:
        for pair in block["pairs"]:
            prefix = f"block_{block['block']}/{pair['uid']}"
            expected_paths.add(worker.store.path(f"{prefix}/summary"))
            expected_paths.update(worker.store.path(f"{prefix}/{arm}/{stage}") for arm in ARMS for stage in stages)
    for path in (worker.store.root / "jobs").rglob("*"):
        require(not path.is_symlink() and (path.is_dir() or path in expected_paths),
                f"Unexpected checkpoint outside the frozen {phase} matrix: {path}")
    rows = [worker.confirm(block, calibration, calibration_sha, phase=phase, per_block=per_block,
                           imprint_inner_ckpt=mode) for block in range(BLOCKS)]
    summary = summarize_confirmation(rows, queue["confirm_blocks"], worker.key_digests,
                                     phase=phase, per_block=per_block)
    return scope_report(summary, per_block, mode=mode if phase == CONFIRM_IMPRINT else None,
                        lineage_sha=worker.store.run_sha)
