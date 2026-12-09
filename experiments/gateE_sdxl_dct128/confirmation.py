"""Production confirmation lineage and phase-specific audit reports."""

from ..gateC_confirm_20261203.stageC2_pgd_pc import config_sha256, file_sha256
from .checkpoints import Checkpoints, publish_json
from .panel import Panel, summarize_confirmation
from .protocol import (ARMS, BLOCK_SIZE, BLOCKS, CONFIRM_CORE, CONFIRM_IMPRINT, CORE_CONDITIONS,
                       IMPRINT_CONDITIONS, IMPRINT_STRATA, IMPRINT_UPDATES, INNER_CHECKPOINT_MODES, PROTOCOL_SHA,
                       STEPS, read, require)


# Byte hashes of the production runner frozen at a2d08f394bc6fab9ac186679480e43ddf41a9b65.
FROZEN_RUN_CODE = {
    "experiments/gateE_sdxl_dct128/assets.py": "6c8d3746460e400a24d2691bd333f8159fa8743ddcbc024e0f66a84aef2d2bfd",
    "experiments/gateE_sdxl_dct128/carrier.py": "d59af1d1f07f9764229d732041bb8eb2ded5b549adf3535757ad53c860d8fe19",
    "experiments/gateE_sdxl_dct128/checkpoints.py": "6b6c3aec29887ee5f81f90da32e1c1ba723231f377d9ac0867926cab4f72d79d",
    "experiments/gateE_sdxl_dct128/cohorts.py": "84292d833ceff5228c726fac7fd56fb14ac018d36829dda56cc15fcb84a9d054",
    "experiments/gateE_sdxl_dct128/panel.py": "c3224748bc3c20c725e489bb8ac8e777ad334c9a2855979e8162f5ab435a97a5",
    "experiments/gateE_sdxl_dct128/protocol.py": "dc8b1cf7b985d7091c39a790f64e405fa7afd77c2edc634f34e8152ffb63c5e1",
    "experiments/gateE_sdxl_dct128/run.py": "42c91a8046dfa7df4a7f791fadb5bd78248b0d04c4376a0ecdc73e0a21005261",
    "experiments/gateE_sdxl_dct128/runtime.py": "3e94862114901c6d34147489891a1a88e9b590ca9cfa133c64abe9baa9c8df01",
    "experiments/gateC_confirm_20261203/gateC_core.py":
        "6e51cc115486e1929a717e192b6a9149bf01500a8a97f14b23aa7fc499b0097a",
    "experiments/gateC_confirm_20261203/stageC2_pgd_pc.py":
        "039961f7a0224fcdcafda1dd871bc33291fbd91c67ea79174a83d303031cf32a",
    "experiments/gateC_confirm_20261203/post_gateC_prep/sdxl_layout_check.py":
        "34da4687c62e3967aa8a8d7de757b05b65a811800aa362e86bb192670dd13912",
    "experiments/gateC_confirm_20261203/post_gateC_prep/native_baselines.py":
        "de00776ee2aa97bfd6594a5aaa88dfdafe746b09fcd9b047d31de31dddb1caf9",
    "experiments/gateD_dct128_20261208/manifest.py": "1b8a691f1ca0f557820ba94f4902c74fdaa0283c22e50ae7acbef5bd7357b406",
    "scripts/defense/run_published_imprint_full.py": "476895a566d94b3c374d77207183a67c038a0679f6fc755eb10c434a3162a908",
    "tools/repo_policy/policy.py": "8df5f7612aca1c23b9787a8162c63a953f4a8eae0c98ae44317e4a3493ff67e3",
}
REVISED_RUN_FILES = {f"experiments/gateE_sdxl_dct128/{name}.py" for name in ("panel", "protocol", "run", "runtime")}


def supports_parent_code(recorded, current):
    return recorded == current or (recorded == FROZEN_RUN_CODE and all(
        current.get(path) == digest for path, digest in FROZEN_RUN_CODE.items() if path not in REVISED_RUN_FILES))


def phase_store(root, name, lineage, *, create):
    directory = root / "confirmation" / name
    path = directory / "phase.json"
    require(path.resolve() == path.absolute(), f"Linked confirmation lineage {path}")
    if not path.is_file():
        require(create and not (directory / "jobs").exists(), f"Missing confirmation lineage {name}")
        publish_json(path, lineage)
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
              "rows_per_block": [per_block] * BLOCKS, "conditions": conditions}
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
