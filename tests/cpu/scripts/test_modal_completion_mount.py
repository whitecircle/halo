"""The Debian WSP image's Halo slice has to satisfy every ``halo`` import ``completion_spans`` loads."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path

import pytest

if importlib.util.find_spec("modal") is None:
    sys.modules["modal"] = types.ModuleType("modal")

from scripts.training.modal.modal_support import attach_halo_completion_labels, halo_completion_label_mounts

_REPO = Path(__file__).resolve().parents[3]


def _module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _mounted_modules(mounts: tuple[tuple[Path, str], ...]) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    for local, remote in mounts:
        if not local.exists():
            raise AssertionError(f"mount source does not exist: {local}")
        remote_rel = Path(remote.removeprefix("/pkg/"))
        sources = list(local.rglob("*.py")) if local.is_dir() else [local]
        for path in sources:
            rel = remote_rel / path.relative_to(local) if local.is_dir() else remote_rel
            name = _module_name(rel)
            if name in modules:
                raise AssertionError(f"{name} is mounted twice")
            modules[name] = path
    return modules


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _absolute_module(current: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    base = current.split(".")[:-1]
    drop = node.level - 1
    if drop:
        base = base[:-drop]
    if node.module:
        return ".".join((*base, node.module))
    return ".".join(base)


def _iter_imports(node: ast.AST):
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        for stmt in node.orelse:
            yield from _iter_imports(stmt)
        return
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_imports(child)


def _halo_imports(path: Path, current: str) -> list[tuple[str, tuple[str, ...]]]:
    found: list[tuple[str, tuple[str, ...]]] = []
    for node in _iter_imports(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "halo" or alias.name.startswith("halo."):
                    found.append((alias.name, ()))
            continue
        assert isinstance(node, ast.ImportFrom)
        module = _absolute_module(current, node)
        if module != "halo" and not module.startswith("halo."):
            continue
        found.append((module, tuple(alias.name for alias in node.names)))
    return found


def _defined_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                names.update(_assigned_names(target))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name.split(".")[0])
    return names


def _assigned_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for elt in target.elts:
            names.update(_assigned_names(elt))
        return names
    return set()


def _unmounted_halo_imports(modules: dict[str, Path], root: str) -> list[str]:
    missing: list[str] = []
    seen: set[str] = set()
    defined: dict[Path, set[str]] = {}

    def names_of(path: Path) -> set[str]:
        if path not in defined:
            defined[path] = _defined_names(path)
        return defined[path]

    def visit(module: str, importer: str) -> None:
        if module in seen or (module != "halo" and not module.startswith("halo.")):
            return
        for index in range(1, module.count(".") + 1):
            visit(".".join(module.split(".")[:index]), module)
        seen.add(module)
        path = modules.get(module)
        if path is None:
            missing.append(f"{importer} imports {module}, which the mount does not include")
            return
        for imported, imported_names in _halo_imports(path, module):
            if not imported_names:
                visit(imported, module)
                continue
            for name in imported_names:
                if name == "*":
                    missing.append(f"{module} star-imports from {imported}")
                    continue
                child = f"{imported}.{name}"
                if child in modules:
                    visit(child, module)
                    continue
                visit(imported, module)
                owner = modules.get(imported)
                if owner is not None and name not in names_of(owner):
                    missing.append(f"{module} imports {name} from {imported}, and {imported} does not define it")

    visit(root, root)
    return missing


def test_attach_uses_the_audited_mount_list():
    assert "halo_completion_label_mounts" in attach_halo_completion_labels.__code__.co_names


def test_completion_span_mount_covers_halo_imports():
    modules = _mounted_modules(halo_completion_label_mounts(_REPO))
    missing = _unmounted_halo_imports(modules, "halo.data.completion_spans")
    assert missing == [], missing


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
