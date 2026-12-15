"""Static and structural repository lints replacing prose rules in watermark2."""

from __future__ import annotations

import ast
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .guard import inspect_runner
from .policy import (
    BASELINE_PINS,
    BLIND_VERIFIER_POLICY,
    COMPUTE_POLICY,
    GATE_C_CONTRACT,
    GS_WORKING_POINT,
    validate_project_state,
)


FORBIDDEN_TRACKED_EXTENSIONS = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".pem",
    ".key",
}
FORBIDDEN_KEY_NAME_RE = re.compile(r"(?i)(^|/)(private_key|secret_key|watermark_secret)[^/]*\.(json|txt|npz|pkl)$")
MAX_NEW_BINARY_BYTES = 5 * 1024 * 1024
HISTORICAL_LARGE_ALLOWLIST = {
    "reports/order_capsule_confirmation_20261115/rows.json",
    "reports/gs_published_conditions_20261111/results.json",
    "reports/geometry_confirmation_20261111/results.json",
    "reports/gs_fingerprint_fixedpoint_20261116/figures/preselected_comparison.png",
    "reports/transported_capsule_observability_20261115/rows.json",
    "reports/shared_channel_binding_20261114/rows.json",
    "reports/order_capsule_development_20261115/rows.json",
    "reports/order_capsule_confirmation_20261115/legacy_rows.json",
}

STALE_PROSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale_paused_claim", re.compile(r"Experiment execution is paused", re.IGNORECASE)),
    ("stale_249_only_claim", re.compile(r"must execute on server 249 only", re.IGNORECASE)),
    ("stale_gpu_457_claim", re.compile(r"physical GPUs 4,\s*5 or 7", re.IGNORECASE)),
)
LOCAL_ABS_PATH_RE = re.compile(r"(?:^|[\s(`'\"])([A-Za-z]:[/\\]Users[/\\][^\s)`'\"]+)")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class LintFinding:
    rule_id: str
    path: str
    detail: str


def _git_ls_files(repo_root: Path) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "-z"], text=True, encoding="utf-8"
    )
    return [name for name in out.split("\0") if name]


def lint_no_weights_or_keys_in_git(
    repo_root: Path, tracked_files: Iterable[str] | None = None
) -> list[LintFinding]:
    """LINT-01: Keep model weights, private keys, and oversized binaries outside Git."""
    findings: list[LintFinding] = []
    files = list(tracked_files) if tracked_files is not None else _git_ls_files(repo_root)
    for rel in files:
        p = repo_root / rel
        ext = p.suffix.lower()
        if ext in FORBIDDEN_TRACKED_EXTENSIONS:
            findings.append(LintFinding("LINT-01", rel, f"Forbidden tracked weight/key extension {ext}"))
        if FORBIDDEN_KEY_NAME_RE.search(rel):
            findings.append(LintFinding("LINT-01", rel, "Forbidden private/secret key filename tracked in Git"))
        if p.exists() and rel not in HISTORICAL_LARGE_ALLOWLIST:
            size = p.stat().st_size
            if size > MAX_NEW_BINARY_BYTES:
                findings.append(
                    LintFinding("LINT-01", rel, f"Tracked file exceeds 5 MiB limit ({size:,} bytes)")
                )
    return findings


def _extract_dict_literal(tree: ast.AST, name: str) -> dict[int, str] | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(node.value, ast.Dict):
                        result: dict[int, str] = {}
                        for k, v in zip(node.value.keys, node.value.values):
                            if isinstance(k, ast.Constant) and isinstance(k.value, int):
                                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                                    result[k.value] = v.value
                                elif isinstance(v, ast.Name):
                                    resolved = _extract_str_constant(tree, v.id)
                                    if resolved is not None:
                                        result[k.value] = resolved
                        return result
    return None


def _extract_str_constant(tree: ast.AST, name: str) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        return node.value.value
    return None


def lint_compute_and_gpu_policy(
    repo_root: Path, tracked_files: Iterable[str] | None = None
) -> list[LintFinding]:
    """LINT-02: Enforce GPU UUID allowlist sync, GPU 6 ban, offline HF env, and no Aliyun mirror."""
    findings: list[LintFinding] = []
    core_rel = "experiments/gateC_confirm_20261203/gateC_core.py"
    core_path = repo_root / core_rel
    if not core_path.exists():
        findings.append(LintFinding("LINT-02", core_rel, "Missing gateC_core.py"))
        return findings

    src = core_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=core_rel)
    doc = ast.get_docstring(tree) or ""
    if "GPU 0 ONLY" in doc:
        findings.append(
            LintFinding("LINT-02", core_rel, "Stale module docstring claims unauthorized 'GPU 0 ONLY'")
        )

    uuids_196 = _extract_dict_literal(tree, "SERVER196_AUTHORIZED_UUIDS")
    uuids_249 = _extract_dict_literal(tree, "SERVER249_AUTHORIZED_UUIDS")
    # The shared Gate C/D runner map pins its existing two device slots.
    expected_196 = {i: uuid for i, uuid in COMPUTE_POLICY.hosts["196"].authorized_gpu_uuids.items() if i in (2, 3)}
    expected_249 = dict(COMPUTE_POLICY.hosts["249"].authorized_gpu_uuids)

    if expected_196.keys() != {2, 3} or uuids_196 != expected_196:
        findings.append(
            LintFinding("LINT-02", core_rel, f"SERVER196_AUTHORIZED_UUIDS={uuids_196!r} != {expected_196!r}")
        )
    if uuids_249 != expected_249:
        findings.append(
            LintFinding("LINT-02", core_rel, f"SERVER249_AUTHORIZED_UUIDS={uuids_249!r} != {expected_249!r}")
        )
    if uuids_249 and 6 in uuids_249:
        findings.append(LintFinding("LINT-02", core_rel, "GPU index 6 is forbidden on server 249"))

    for env_key, env_val in COMPUTE_POLICY.offline_env.items():
        expected_assign = f'os.environ["{env_key}"] = "{env_val}"'
        if expected_assign not in src:
            findings.append(
                LintFinding("LINT-02", core_rel, f"Missing offline enforcement: {expected_assign}")
            )

    for runner_rel in (
        "experiments/gateC_confirm_20261203/stageC1_confirm100_runner.py",
        "experiments/gateC_confirm_20261203/stageC2_pgd_pc.py",
        "experiments/gateC_confirm_20261203/stageC3_null2000_audit.py",
    ):
        rp = repo_root / runner_rel
        if rp.exists():
            rsrc = rp.read_text(encoding="utf-8")
            if "bind_authorized_gpu" not in rsrc:
                findings.append(LintFinding("LINT-02", runner_rel, "Runner does not call bind_authorized_gpu"))

    files = list(tracked_files) if tracked_files is not None else _git_ls_files(repo_root)
    for rel in files:
        if not rel.endswith((".py", ".sh", ".ps1")):
            continue
        if rel.startswith("tools/repo_policy/") or rel.startswith("tests/test_repo_policy"):
            continue
        p = repo_root / rel
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
            for host in COMPUTE_POLICY.forbidden_pypi_hosts:
                if host in txt:
                    findings.append(LintFinding("LINT-02", rel, f"Forbidden PyPI mirror {host!r} referenced"))
    return findings


def lint_gs_strict_working_point(repo_root: Path) -> list[LintFinding]:
    """LINT-03: Enforce strict GS working point BA > 181/256 (matches >= 182)."""
    findings: list[LintFinding] = []
    nb_rel = "experiments/gateC_confirm_20261203/post_gateC_prep/native_baselines.py"
    nb_path = repo_root / nb_rel
    if not nb_path.exists():
        findings.append(LintFinding("LINT-03", nb_rel, "Missing native_baselines.py"))
    else:
        tree = ast.parse(nb_path.read_text(encoding="utf-8"), filename=nb_rel)
        accept_min = None
        gs_bits = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and isinstance(node.value, ast.Constant):
                        if t.id == "GS_ACCEPT_MIN":
                            accept_min = node.value.value
                        elif t.id == "GS_BITS":
                            gs_bits = node.value.value
        if gs_bits != GS_WORKING_POINT.bits or accept_min != GS_WORKING_POINT.accept_min_matches:
            findings.append(
                LintFinding(
                    "LINT-03",
                    nb_rel,
                    f"Expected GS_BITS={GS_WORKING_POINT.bits}, GS_ACCEPT_MIN={GS_WORKING_POINT.accept_min_matches}; got ({gs_bits}, {accept_min})",
                )
            )

    c3_rel = "experiments/gateC_confirm_20261203/stageC3_null2000_audit.py"
    c3_path = repo_root / c3_rel
    if c3_path.exists():
        tree = ast.parse(c3_path.read_text(encoding="utf-8"), filename=c3_rel)
        found_strict_181 = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                comp = node.comparators[0]
                if isinstance(comp, ast.Constant) and comp.value == 181:
                    if isinstance(node.ops[0], ast.Gt):
                        found_strict_181 += 1
                    else:
                        findings.append(
                            LintFinding("LINT-03", c3_rel, f"Non-strict comparison against 181 at line {node.lineno}")
                        )
        if found_strict_181 < 2:
            findings.append(
                LintFinding("LINT-03", c3_rel, f"Expected >=2 strict `> 181` checks (spatial & dct), found {found_strict_181}")
            )
    return findings


def lint_private_verifier_isolation(repo_root: Path) -> list[LintFinding]:
    """LINT-04: Enforce released-mode default and private-input isolation in Stage C2."""
    findings: list[LintFinding] = []
    c2_rel = "experiments/gateC_confirm_20261203/stageC2_pgd_pc.py"
    c2_path = repo_root / c2_rel
    if not c2_path.exists():
        return [LintFinding("LINT-04", c2_rel, "Missing stageC2_pgd_pc.py")]

    src = c2_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=c2_rel)
    found_default_released = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            args = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            if "--target-mode" in args:
                defaults = {kw.arg: kw.value for kw in node.keywords}
                dval = defaults.get("default")
                if isinstance(dval, ast.Constant) and dval.value == GATE_C_CONTRACT.c2_default_target_mode:
                    found_default_released = True
                else:
                    findings.append(
                        LintFinding("LINT-04", c2_rel, f"--target-mode default must be {GATE_C_CONTRACT.c2_default_target_mode!r}")
                    )
    if not found_default_released:
        findings.append(LintFinding("LINT-04", c2_rel, "Could not verify --target-mode default='released'"))
    return findings


def lint_frozen_artifacts_and_splits(repo_root: Path) -> list[LintFinding]:
    """LINT-05: Validate frozen Gate C calibration, cohort, aux fit, and Null-2000 provenance."""
    findings: list[LintFinding] = []
    frozen_dir = repo_root / "experiments/gateC_confirm_20261203/stageC1_frozen"
    null_path = repo_root / "experiments/gateC_confirm_20261203/stageC3_results/null2000_rgb_audit.json"

    cohort_p = frozen_dir / "expected_imprint_cohort.json"
    cal_p = frozen_dir / "cal50_frozen_thresholds.json"
    aux_p = frozen_dir / "tripwire_appD_aux_fit.json"

    for p in (cohort_p, cal_p, aux_p, null_path):
        if not p.exists():
            findings.append(LintFinding("LINT-05", str(p.relative_to(repo_root)), "Missing frozen artifact"))
    if findings:
        return findings

    cohort = json.loads(cohort_p.read_text(encoding="utf-8"))
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    aux = json.loads(aux_p.read_text(encoding="utf-8"))
    null_doc = json.loads(null_path.read_text(encoding="utf-8"))

    m_digests = {
        "cohort": cohort.get("manifest_sha256"),
        "cal50": cal.get("manifest_sha256"),
        "aux": aux.get("manifest_sha256"),
        "null2000": null_doc.get("manifest_sha256"),
    }
    for label, d in m_digests.items():
        if not (isinstance(d, str) and SHA256_RE.match(d)):
            findings.append(LintFinding("LINT-05", f"stageC1_frozen:{label}", f"Invalid manifest_sha256: {d!r}"))
    if len(set(m_digests.values())) != 1:
        findings.append(LintFinding("LINT-05", "stageC1_frozen", f"manifest_sha256 mismatch across frozen artifacts: {m_digests}"))

    if cohort.get("cal_sha256") != null_doc.get("cal_sha256"):
        findings.append(LintFinding("LINT-05", "stageC3_results/null2000_rgb_audit.json", "cal_sha256 differs from frozen cohort"))

    arms = cohort.get("arms", {})
    for arm in GATE_C_CONTRACT.headline_arms:
        a = arms.get(arm, {})
        if tuple(a.get("pos_list", [])) != GATE_C_CONTRACT.all_pos or a.get("is_headline") is not True:
            findings.append(LintFinding("LINT-05", "stageC1_frozen/expected_imprint_cohort.json", f"Headline arm {arm} cohort mismatch"))
        if set(a.get("coco_pos", [])) & set(a.get("sdp_pos", [])):
            findings.append(LintFinding("LINT-05", "stageC1_frozen/expected_imprint_cohort.json", f"COCO/SDP overlap in {arm}"))
    for arm in GATE_C_CONTRACT.nested_control_arms:
        a = arms.get(arm, {})
        if tuple(a.get("pos_list", [])) != GATE_C_CONTRACT.nested_pos or a.get("is_headline") is not False:
            findings.append(LintFinding("LINT-05", "stageC1_frozen/expected_imprint_cohort.json", f"Nested control arm {arm} cohort mismatch"))

    if null_doc.get("n_nulls") != GATE_C_CONTRACT.null_cohort_size:
        findings.append(LintFinding("LINT-05", "stageC3_results/null2000_rgb_audit.json", f"Expected n_nulls={GATE_C_CONTRACT.null_cohort_size}"))
    return findings


def lint_submodule_pins(repo_root: Path) -> list[LintFinding]:
    """LINT-06: Verify git submodule commits match typed BASELINE_PINS."""
    findings: list[LintFinding] = []
    out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-tree", "HEAD", "third_party/"],
        text=True,
        encoding="utf-8",
    )
    observed: dict[str, str] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[1] == "commit":
            observed[parts[3]] = parts[2]
    for pin in BASELINE_PINS.values():
        if pin.submodule_path:
            got = observed.get(pin.submodule_path)
            if got != pin.commit:
                findings.append(
                    LintFinding("LINT-06", pin.submodule_path, f"Submodule pin {got!r} != expected {pin.commit!r}")
                )
    return findings


def lint_project_state(repo_root: Path) -> list[LintFinding]:
    """LINT-07: Validate project_state.json schema and consistency with code."""
    rel = "project_state.json"
    p = repo_root / rel
    if not p.exists():
        return [LintFinding("LINT-07", rel, "Missing project_state.json")]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return [LintFinding("LINT-07", rel, f"Invalid JSON: {exc}")]
    return [LintFinding("LINT-07", rel, err) for err in validate_project_state(data, repo_root)]


def lint_active_docs(
    repo_root: Path, tracked_files: Iterable[str] | None = None
) -> list[LintFinding]:
    """LINT-08 (--strict-docs): Enforce active markdown link integrity, no local abs paths, no stale prose."""
    findings: list[LintFinding] = []
    files = list(tracked_files) if tracked_files is not None else _git_ls_files(repo_root)
    active_mds = [
        f
        for f in files
        if f.endswith(".md")
        and (not f.startswith("reports/") or f == "reports/README.md")
    ]
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    for rel in active_mds:
        p = repo_root / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if "github.com/lylei5/" in txt:
            findings.append(LintFinding("LINT-08", rel, "Stale github.com/lylei5/ URL"))
        if LOCAL_ABS_PATH_RE.search(txt):
            findings.append(LintFinding("LINT-08", rel, "Hardcoded machine-local absolute path"))
        if rel in ("AGENTS.md", "README.md") or rel.startswith("docs/"):
            for label, pat in STALE_PROSE_PATTERNS:
                if pat.search(txt):
                    findings.append(LintFinding("LINT-08", rel, f"Stale/contradictory prose matched {label}"))
        # Broken-link check applies to active docs/instructions (root, docs/, reports/README.md, codex_*, module READMEs).
        # Archived historical reports and presentations are excluded from link-rot checks against pruned docs.
        is_archived_history = (
            rel.startswith("presentations/")
            or (rel.startswith("experiments/") and rel.endswith(("/report.md", "/exp2_summary.md")))
        )
        if is_archived_history:
            continue
        # Strip LaTeX math spans before scanning markdown links so expressions like E[A'](1-2p) aren't parsed as links.
        txt_no_math = re.sub(r"\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\$[^$\n]+\$", "", txt, flags=re.DOTALL)
        for m in link_re.finditer(txt_no_math):
            target = m.group(2).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            if re.match(r"^[A-Za-z]:[/\\]", target):
                continue
            clean = target.split("#")[0].split(":")[0]
            if not clean:
                continue
            if not ((p.parent / clean).resolve().exists() or (repo_root / clean).resolve().exists()):
                findings.append(LintFinding("LINT-08", rel, f"Broken relative link: {target}"))
    return findings


def lint_blind_verifier_constants_sync(repo_root: Path) -> list[LintFinding]:
    """LINT-09: Verify gateC_core.verify_sample_blind reference thresholds match BLIND_VERIFIER_POLICY."""
    findings: list[LintFinding] = []
    core_rel = "experiments/gateC_confirm_20261203/gateC_core.py"
    core_path = repo_root / core_rel
    if not core_path.exists():
        return [LintFinding("LINT-09", core_rel, "Missing gateC_core.py")]
    tree = ast.parse(core_path.read_text(encoding="utf-8"), filename=core_rel)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "verify_sample_blind":
            found = True
            kw_defaults = {
                arg.arg: val.value
                for arg, val in zip(node.args.kwonlyargs, node.args.kw_defaults)
                if isinstance(val, ast.Constant)
            }
            if kw_defaults.get("ref_z1_th") != BLIND_VERIFIER_POLICY.ref_z1_threshold:
                findings.append(
                    LintFinding(
                        "LINT-09",
                        core_rel,
                        f"verify_sample_blind ref_z1_th={kw_defaults.get('ref_z1_th')!r} != {BLIND_VERIFIER_POLICY.ref_z1_threshold!r}",
                    )
                )
            if kw_defaults.get("ref_torig_th") != BLIND_VERIFIER_POLICY.ref_torig_threshold:
                findings.append(
                    LintFinding(
                        "LINT-09",
                        core_rel,
                        f"verify_sample_blind ref_torig_th={kw_defaults.get('ref_torig_th')!r} != {BLIND_VERIFIER_POLICY.ref_torig_threshold!r}",
                    )
                )
            break
    if not found:
        findings.append(LintFinding("LINT-09", core_rel, "Missing verify_sample_blind function"))
    return findings


def lint_no_numeric_cuda_visible_devices(
    repo_root: Path, tracked_files: Iterable[str] | None = None
) -> list[LintFinding]:
    """LINT-10: Ban hardcoded numeric CUDA_VISIBLE_DEVICES assignments in Gate C runners."""
    findings: list[LintFinding] = []
    files = list(tracked_files) if tracked_files is not None else _git_ls_files(repo_root)
    numeric_cvd = re.compile(r"^\d+(?:\s*,\s*\d+)*$")
    for rel in files:
        if not (rel.startswith("experiments/gateC_confirm_20261203/") and rel.endswith(".py")):
            continue
        if "/tests/" in rel:
            continue
        p = repo_root / rel
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Subscript)
                        and isinstance(target.slice, ast.Constant)
                        and target.slice.value == "CUDA_VISIBLE_DEVICES"
                        and numeric_cvd.match(node.value.value.strip())
                    ):
                        findings.append(
                            LintFinding(
                                "LINT-10",
                                rel,
                                f"Hardcoded numeric CUDA_VISIBLE_DEVICES={node.value.value!r} at line {node.lineno}; bind by GPU UUID",
                            )
                        )
    return findings


def run_all_lints(repo_root: Path, *, strict_docs: bool = False) -> list[LintFinding]:
    tracked = _git_ls_files(repo_root)
    findings: list[LintFinding] = []
    findings.extend(lint_no_weights_or_keys_in_git(repo_root, tracked))
    findings.extend(lint_compute_and_gpu_policy(repo_root, tracked))
    findings.extend(lint_gs_strict_working_point(repo_root))
    findings.extend(lint_private_verifier_isolation(repo_root))
    findings.extend(lint_frozen_artifacts_and_splits(repo_root))
    findings.extend(lint_submodule_pins(repo_root))
    findings.extend(lint_project_state(repo_root))
    findings.extend(lint_blind_verifier_constants_sync(repo_root))
    findings.extend(lint_no_numeric_cuda_visible_devices(repo_root, tracked))
    for rel in tracked:
        if not rel.endswith(".py") or not rel.startswith(("experiments/", "scripts/")) or "/tests/" in rel:
            continue
        path = repo_root / rel
        if path.is_file():
            findings.extend(LintFinding("LINT-11", rel, error) for error in inspect_runner(rel, path.read_bytes()))
    if strict_docs:
        findings.extend(lint_active_docs(repo_root, tracked))
    return findings
