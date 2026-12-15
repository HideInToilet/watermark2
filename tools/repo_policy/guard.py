"""Static checks of offline loading and process and path boundaries in Python runners."""
import ast
from hashlib import sha256
from pathlib import PurePosixPath

from .policy import COMPUTE_POLICY

# Existing replay sources resolve preinstalled directories. An edit must make offline loading explicit.
FROZEN_LOADERS = {
    "experiments/gateAB_blind_gspp_20261202/exp_gateAB_runner.py":
        "273826f86c83d70435a6fc8484a30a5c6c680081f5b204ea9d6a5bcd45d00ebb",
    "experiments/gateC_confirm_20261203/stageC0_dev50_audit.py":
        "f76e0903cf648a4041e11e63880fcb33d7863634daca830f02d78b055ed0fe6c",
    "experiments/gateC_confirm_20261203/stageC1_confirm100_runner.py":
        "b820da255d4ebccd0e25f1276948f4b8b88a8d0b75015fce1d5239485d87d5f2",
    "experiments/orthogonal_magnitude_pilot_20261202/exp1_196_runner.py":
        "a6f4cbe18efe4d0786c46f312b4f33a119ffdce9c7eb35988b682285535255ef",
}
LOADERS = {"from_pretrained", "hf_hub_download", "snapshot_download"}
PROJECT = PurePosixPath(COMPUTE_POLICY.hosts["249"].workspace_root)


def _own_group(call, parents):
    if not call.args or not isinstance(call.args[0], ast.Attribute):
        return False
    pid = call.args[0]
    if pid.attr != "pid" or not isinstance(pid.value, ast.Name):
        return False
    scope = call
    while scope in parents and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        scope = parents[scope]
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    bindings = [n for n in ast.walk(scope) if isinstance(n, ast.Name)
                and n.id == pid.value.id and isinstance(n.ctx, ast.Store)]
    if len(bindings) != 1:
        return False
    assignment = parents[bindings[0]]
    return (assignment in scope.body and isinstance(assignment, ast.Assign)
            and assignment.lineno < call.lineno and isinstance(assignment.value, ast.Call)
            and ast.unparse(assignment.value.func) == "subprocess.Popen"
            and any(k.arg == "start_new_session" and isinstance(k.value, ast.Constant)
                    and k.value.value is True for k in assignment.value.keywords))


def inspect_runner(rel: str, source: bytes):
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as exc:
        yield f"Cannot parse line {exc.lineno}"
        return
    aliases = {}
    frozen = FROZEN_LOADERS.get(rel) == sha256(source).hexdigest()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for item in node.names:
                prefix = node.module + "." if isinstance(node, ast.ImportFrom) and node.module else ""
                aliases[item.asname or item.name] = prefix + item.name
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = ast.unparse(node.func)
        lead, sep, tail = func.partition(".")
        func = aliases.get(lead, lead) + sep + tail
        name = func.split(".")[-1]
        if func in ("os.kill", "os.killpg"):
            # A watchdog may signal only its own process group via its child handle.
            parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
            if func != "os.killpg" or not _own_group(node, parents):
                yield f"Line {node.lineno}: unmanaged process signal"
        if name in LOADERS and not frozen:
            if not any(kw.arg=="local_files_only" and isinstance(kw.value, ast.Constant)
                       and kw.value.value is True for kw in node.keywords):
                yield f"Line {node.lineno}: {name} requires local_files_only=True"
        if name in {"open","remove","unlink","rmdir","rmtree","rename","replace","move","mkdir","makedirs",
                    "write_text","write_bytes","copyfile","copy2","touch"}:
            for arg in ast.walk(node):
                if isinstance(arg,ast.Constant) and isinstance(arg.value,str) and arg.value.startswith(str(PROJECT.parent)+"/"):
                    path = PurePosixPath(arg.value)
                    if ".." in path.parts or not path.is_relative_to(PROJECT):
                        yield f"Line {node.lineno}: literal file operation outside project"
                        break
