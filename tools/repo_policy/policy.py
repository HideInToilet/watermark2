"""Typed single source of truth for compute policy, baseline pins, and project state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class HostComputePolicy:
    host: str
    workspace_root: str
    hf_home: str
    authorized_gpu_uuids: Mapping[int, str]
    excluded_gpu_indices: tuple[int, ...] = ()
    max_concurrent_gpus: int = 2
    primary_python: str = ""


@dataclass(frozen=True)
class ComputePolicy:
    hosts: Mapping[str, HostComputePolicy]
    local_compute_allowed: bool = False
    local_model_downloads_allowed: bool = False
    local_code_and_doc_work_allowed: bool = True
    offline_env: Mapping[str, str] = None  # type: ignore[assignment]
    pypi_index: str = "https://pypi.tuna.tsinghua.edu.cn/simple/"
    forbidden_pypi_hosts: tuple[str, ...] = ("mirrors.aliyun.com",)

    def __post_init__(self) -> None:
        if self.offline_env is None:
            object.__setattr__(
                self,
                "offline_env",
                {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )


COMPUTE_POLICY = ComputePolicy(
    hosts={
        "196": HostComputePolicy(
            host="196",
            workspace_root="/data/liyanlei/watermark2_exp",
            hf_home="/data/liyanlei/huggingface",
            authorized_gpu_uuids={
                0: "GPU-71ab6141-d73f-bb46-c691-043588feffa4",
                1: "GPU-de8df596-f835-cf49-ff24-97ac7e6e2a09",
                2: "GPU-a2e11b2f-60b2-0ac3-4053-97aafc75e2de",
                3: "GPU-3caee5f7-b7d6-3e8e-88ed-e4947765f745",
            },
            excluded_gpu_indices=(),
            max_concurrent_gpus=4,
        ),
        "249": HostComputePolicy(
            host="249",
            workspace_root="/data0/liyanlei/watermark_research",
            hf_home="/data0/liyanlei/watermark_research/cache/huggingface",
            authorized_gpu_uuids={
                5: "GPU-e6f35928-0155-f121-e707-1eaf3c14965c",
                7: "GPU-9644fb82-cb6f-7311-8017-eaee41409bb7",
            },
            excluded_gpu_indices=(6,),
            max_concurrent_gpus=2,
            primary_python="/data0/liyanlei/watermark_research/envs/semantic_forgery_py310/bin/python",
        ),
    }
)


@dataclass(frozen=True)
class GSWorkingPoint:
    bits: int = 256
    repetitions: int = 64
    strict_gt_numerator: int = 181
    accept_min_matches: int = 182
    tie_decodes_to: int = 0

    def is_accepted(self, matches: int) -> bool:
        if type(matches) is not int or not (0 <= matches <= self.bits):
            raise ValueError(f"Expected integer match count in [0, {self.bits}], got {matches!r}")
        return matches >= self.accept_min_matches


GS_WORKING_POINT = GSWorkingPoint()


@dataclass(frozen=True)
class BaselinePin:
    name: str
    upstream: str
    commit: str
    status: str
    submodule_path: str | None = None
    parameters: Mapping[str, Any] | None = None


BASELINE_PINS: dict[str, BaselinePin] = {
    "semantic-forgery": BaselinePin(
        name="semantic-forgery",
        upstream="https://github.com/and-mill/semantic-forgery",
        commit="ca68950cd7b53b8438a49580f134b2a0db28d778",
        status="pinned_submodule",
        submodule_path="third_party/semantic-forgery",
        parameters={"imprint_paper_updates": 150, "imprint_code_updates": 151},
    ),
    "geodistort-wm": BaselinePin(
        name="geodistort-wm",
        upstream="https://github.com/chengyi-chris/geodistort-wm",
        commit="72880c9bb1cee0b04bcb2433deb2ab2cc95ff622",
        status="pinned_submodule_incomplete_upstream",
        submodule_path="third_party/geodistort-wm",
    ),
    "SemBind": BaselinePin(
        name="SemBind",
        upstream="https://github.com/XinZhang1999/SemBind",
        commit="337c9f90a150157ac1d410208ae20e6530ca8cdd",
        status="released_masker_plus_paper_completed_binding",
        parameters={
            "masker_bits": 1024,
            "masker_sha256": "85f98477bc5c3ae37d429b527d852384fefe70a4c69b25b483759635f3e9ebfd",
            "model_source_sha256": "ee22217258acd3c86899ce616cc5d7dbb6d14948208145a1daa7ace0c1943da3",
        },
    ),
    "PGID": BaselinePin(
        name="PGID",
        upstream="https://github.com/MinhQDuong/PGID",
        commit="dc4ad963ffefcb4cf84340084db617472983d3e0",
        status="pinned_official",
        parameters={
            "F_gs_tr_t2s": {"k": 15, "s": 3, "gamma": 0.001},
            "F_prc": {"k": 7, "s": 3, "gamma": 0.001},
            "R": {"k": 10, "s": 1, "gamma": 0.045},
        },
    ),
    "SEAL": BaselinePin(
        name="SEAL",
        upstream="https://github.com/Kasraarabi/SEAL",
        commit="92d31b31b93a6e373fe88a584c640beafb68c6fa",
        status="pinned_official_plus_paper_salt_path",
        parameters={"k": 1024, "b": 7, "tau": 2.3, "nmatch_min": 12, "public_seed": 42, "salt_bytes": 32},
    ),
    "WAVES": BaselinePin(
        name="WAVES",
        upstream="https://github.com/umd-huang-lab/WAVES",
        commit="1477635d306d6f8c77a588e6441bd4ba301a1f7a",
        status="pinned_official",
    ),
    "CopyNCE": BaselinePin(
        name="CopyNCE",
        upstream="https://github.com/eddielyc/CopyNCE",
        commit="c2223d18abf3289202666a0d2b9db1c3a7f1b483",
        status="pinned_official",
    ),
    "CSI": BaselinePin(
        name="CSI-Attack",
        upstream="https://github.com/ZhengGao-30/CSI-Attack",
        commit="8723e362835a6a61efd11b61f677b3321face3fa",
        status="excluded_has_detector_feedback",
        parameters={"has_detector_feedback": True},
    ),
    "PAI": BaselinePin(
        name="PAI",
        upstream="https://github.com/QingyuLiu/PAI",
        commit="9ebc58d1a106e7155347f0d1f186e67313a4b0cf",
        status="blocked_missing_upstream_artifacts",
        parameters={"missing": ["pca_reference.npy", "self.SDXL", "origin_img_path"]},
    ),
}


@dataclass(frozen=True)
class GateCContract:
    headline_arms: tuple[str, ...] = ("adjswap_tail_1024_64", "tripwire_appD_dinov2_128")
    nested_control_arms: tuple[str, ...] = (
        "dct_tail_r24_2048_128",
        "tripwire_full_sscd_128",
        "farswap_tail_1024_64",
    )
    all_pos: tuple[int, ...] = tuple(range(20))
    nested_pos: tuple[int, ...] = (0, 1, 2, 3, 10, 11, 12, 13)
    coco_pos_all: tuple[int, ...] = tuple(range(10))
    sdp_pos_all: tuple[int, ...] = tuple(range(10, 20))
    num_confirm_blocks: int = 5
    null_cohort_size: int = 2000
    c2_default_target_mode: str = "released"


GATE_C_CONTRACT = GateCContract()


@dataclass(frozen=True)
class BlindVerifierPolicy:
    ref_z1_threshold: float = 5.0
    ref_torig_threshold: float = 2.0
    z2_is_diagnostic_only: bool = True
    valid_verdicts: tuple[str, ...] = ("Watermarked", "Forged", "Unverified", "Unwatermarked")
    valid_statuses: tuple[str, ...] = ("ok", "invalid_ref", "missing", "runtime_error")


BLIND_VERIFIER_POLICY = BlindVerifierPolicy()


def validate_null_union_consistency(
    per_key_hits: list[int] | tuple[int, ...], union_hits: int, n_photos: int
) -> None:
    """Enforce exact set-union bounds: max(per_key_hits) <= union_hits <= min(n_photos, sum(per_key_hits))."""
    if type(n_photos) is not int or n_photos <= 0:
        raise ValueError(f"n_photos must be a positive int, got {n_photos!r}")
    if type(union_hits) is not int or not (0 <= union_hits <= n_photos):
        raise ValueError(f"union_hits must be an int in [0, {n_photos}], got {union_hits!r}")
    if not per_key_hits:
        if union_hits != 0:
            raise ValueError("union_hits must be 0 when per_key_hits is empty")
        return
    for h in per_key_hits:
        if type(h) is not int or not (0 <= h <= n_photos):
            raise ValueError(f"Each per_key_hits entry must be an int in [0, {n_photos}], got {h!r}")
    lo = max(per_key_hits)
    hi = min(n_photos, sum(per_key_hits))
    if not (lo <= union_hits <= hi):
        raise ValueError(
            f"Inconsistent null union_hits={union_hits}: must satisfy {lo} <= union_hits <= {hi}"
        )


def validate_env_offline_contract(
    env: Mapping[str, Any],
    host_policy: HostComputePolicy | None,
    resolved_uuids: Mapping[int, str] | None = None,
) -> list[str]:
    """Validate offline HuggingFace flags, optional host-pinned HF_HOME, and UUID-only CUDA_VISIBLE_DEVICES."""
    errors: list[str] = []
    if not isinstance(env, Mapping):
        return ["env must be a mapping"]
    for key, expected in COMPUTE_POLICY.offline_env.items():
        if env.get(key) != expected:
            errors.append(f"env[{key!r}] must equal {expected!r}, got {env.get(key)!r}")
    # HF_HOME is optional in caller env because bind_authorized_gpu sets it per host;
    # if explicitly supplied, it must match host_policy.hf_home exactly (no traversal).
    if "HF_HOME" in env and env["HF_HOME"] is not None:
        hf_home = env["HF_HOME"]
        if not isinstance(hf_home, str) or not hf_home.strip() or ".." in hf_home.split("/"):
            errors.append(f"Invalid env['HF_HOME']: {hf_home!r}")
        elif host_policy is not None and hf_home.rstrip("/") != host_policy.hf_home.rstrip("/"):
            errors.append(
                f"env['HF_HOME']={hf_home!r} does not match host {host_policy.host} cache {host_policy.hf_home!r}"
            )
    if "CUDA_VISIBLE_DEVICES" in env and env["CUDA_VISIBLE_DEVICES"] is not None:
        raw_cvd = env["CUDA_VISIBLE_DEVICES"]
        if not isinstance(raw_cvd, str) or not raw_cvd.strip():
            errors.append("env['CUDA_VISIBLE_DEVICES'] must be a non-empty UUID string when specified")
        else:
            tokens = [tok.strip() for tok in raw_cvd.split(",")]
            if len(set(tokens)) != len(tokens) or any(not tok.startswith("GPU-") for tok in tokens):
                errors.append(
                    f"env['CUDA_VISIBLE_DEVICES'] must use pinned NVIDIA UUIDs ('GPU-...'), got {raw_cvd!r}"
                )
            elif host_policy and (not set(tokens) <= set(host_policy.authorized_gpu_uuids.values())
                                  or len(tokens) > host_policy.max_concurrent_gpus):
                errors.append("CUDA_VISIBLE_DEVICES contains unapproved devices or exceeds host capacity")
            elif resolved_uuids is not None and set(tokens) != set(resolved_uuids.values()):
                errors.append(
                    f"env['CUDA_VISIBLE_DEVICES'] UUIDs {tokens!r} do not match resolved_uuids {sorted(resolved_uuids.values())!r}"
                )
    return errors


REQUIRED_STATE_KEYS = {
    "schema_version",
    "project_name",
    "updated_at",
    "status",
    "active_experiment",
    "execution_authorized",
    "active_runs",
    "queued_runs",
    "evidence_index",
    "latest_progress_report",
    "gate_c_artifacts",
    "compute_hosts",
    "pypi_index",
    "automatic_aliyun_fallback",
    "local_compute_allowed",
}

FORBIDDEN_DUPLICATE_TOP_KEYS = {
    "allowed_gpu_indices",
    "excluded_gpu_indices",
    "max_concurrent_gpus",
}


ARTIFACT_METADATA = {
    "gate_e_artifacts": {"imprint_measured": bool},
    "gate_g_artifacts": {
        "binding_cases": int, "projected_imprint_measured": bool, "issuer_fresh_indices": list,
        "issuer_fresh_imprint_measured": bool, "draft_imprint_measured": bool, "draft_advance": bool,
        "xl_imprint_measured": bool, "xl_sources_per_batch": int, "xl_key_blocks": int,
        "screened_count": int, "default_sample_limit": int, "full_run_scheduled": bool,
    },
}


def validate_project_state(data: dict[str, Any], repo_root: Path) -> list[str]:
    """Validate project_state.json against the strict schema v4 contract."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["project_state.json root must be a JSON object"]

    missing = sorted(REQUIRED_STATE_KEYS - set(data.keys()))
    if missing:
        errors.append(f"Missing required keys: {missing}")

    dups = sorted(FORBIDDEN_DUPLICATE_TOP_KEYS & set(data.keys()))
    if dups:
        errors.append(f"Forbidden duplicated top-level GPU keys (live under compute_hosts): {dups}")

    if data.get("schema_version") != 4:
        errors.append(f"Expected schema_version == 4, got {data.get('schema_version')!r}")

    if data.get("project_name") != "watermark2":
        errors.append(f"Expected project_name == 'watermark2', got {data.get('project_name')!r}")

    if data.get("pypi_index") != COMPUTE_POLICY.pypi_index:
        errors.append(f"pypi_index mismatch: {data.get('pypi_index')!r}")

    if data.get("automatic_aliyun_fallback") is not False:
        errors.append("automatic_aliyun_fallback must be false")

    if data.get("local_compute_allowed") is not False:
        errors.append("local_compute_allowed must be false")

    # Reject multi-paragraph prose essays stuffed into state JSON strings.
    def _walk_strings(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, str):
            if "github.com/lylei5/" in obj:
                errors.append(f"Stale lylei5 GitHub URL at {prefix}")
            if len(obj) > 300:
                errors.append(f"Prose bloat in machine state ({len(obj)} chars > 300) at {prefix}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk_strings(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _walk_strings(v, f"{prefix}[{idx}]")

    _walk_strings(data)

    def require_file(name: str, rel: Any) -> None:
        if isinstance(rel, str) and rel and not Path(rel).is_absolute():
            try:
                path = (repo_root / rel).resolve()
                if path.is_relative_to(repo_root.resolve()) and path.is_file():
                    return
            except (OSError, RuntimeError, ValueError):
                pass
        errors.append(f"Referenced file {name}={rel!r} does not exist inside the repository")

    for key in ("evidence_index", "latest_progress_report", "p1_quality_report"):
        if key in data or key in REQUIRED_STATE_KEYS:
            require_file(key, data.get(key))
    for group, entries in data.items():
        if group.startswith("gate_") and group.endswith("_artifacts"):
            if not isinstance(entries, dict):
                errors.append(f"{group} must be a JSON object")
                continue
            for key, rel in entries.items():
                expected_type = ARTIFACT_METADATA.get(group, {}).get(key)
                if expected_type is None:
                    require_file(f"{group}.{key}", rel)
                elif type(rel) is not expected_type:
                    errors.append(f"{group}.{key} must be {expected_type.__name__}")
                elif expected_type is list and any(type(i) is not int or i < 0 for i in rel):
                    errors.append(f"{group}.{key} must contain nonnegative integer indices")
                elif key == "full_run_scheduled" and rel and data.get("execution_authorized") is not True:
                    errors.append("A full run requires execution authorization")

    if type(data.get("execution_authorized")) is not bool:
        errors.append("execution_authorized must be boolean")
    for key in ("active_runs", "queued_runs"):
        if not isinstance(data.get(key), list) or (not data.get("execution_authorized") and data.get(key)):
            errors.append(f"{key} must be a list and empty without authorization")
    if str(data.get("status")).endswith("_paused") and data.get("execution_authorized") is not False:
        errors.append("Paused execution cannot be authorized")

    # Validate compute_hosts matches COMPUTE_POLICY exactly.
    hosts = data.get("compute_hosts")
    if not isinstance(hosts, dict):
        errors.append("compute_hosts must be a JSON object")
    else:
        if hosts.keys() != COMPUTE_POLICY.hosts.keys():
            errors.append("compute_hosts must contain exactly the authorized hosts")
        for host_name, expected in COMPUTE_POLICY.hosts.items():
            entry = hosts.get(host_name)
            if not isinstance(entry, dict):
                errors.append(f"Missing compute_hosts.{host_name}")
                continue
            allowed = entry.get("allowed_gpu_indices")
            excluded = entry.get("excluded_gpu_indices")
            if entry.get("workspace_root") != expected.workspace_root:
                errors.append(f"compute_hosts.{host_name}.workspace_root differs from policy")
            if entry.get("primary_python", "") != expected.primary_python:
                errors.append(f"compute_hosts.{host_name}.primary_python differs from policy")
            if not all(isinstance(a, list) and all(type(i) is int for i in a) for a in (allowed, excluded)):
                errors.append(f"compute_hosts.{host_name} requires lists of integer GPU indices")
                continue
            expected_allowed = sorted(expected.authorized_gpu_uuids.keys())
            if allowed != expected_allowed:
                errors.append(
                    f"compute_hosts.{host_name}.allowed_gpu_indices={allowed!r} != {expected_allowed!r}"
                )
            if excluded != list(expected.excluded_gpu_indices):
                errors.append(
                    f"compute_hosts.{host_name}.excluded_gpu_indices={excluded!r} != {list(expected.excluded_gpu_indices)!r}"
                )
            if entry.get("max_concurrent_gpus") != expected.max_concurrent_gpus:
                errors.append(f"compute_hosts.{host_name}.max_concurrent_gpus must be {expected.max_concurrent_gpus}")
            if set(allowed or []) & set(excluded or []):
                errors.append(f"compute_hosts.{host_name} allowed & excluded GPUs intersect")
            if host_name == "249" and 6 not in (excluded or []):
                errors.append("Server 249 must explicitly exclude GPU 6")

    return errors
