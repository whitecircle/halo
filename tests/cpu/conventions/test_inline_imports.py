"""A function-local import loads only an optional or arch-specific third-party dependency that may be absent at runtime
(CLAUDE.md, Code style). ruff's PLC0415 makes each one carry its marker; this refuses the marker on a first-party or
standard-library module, which is never absent, so the import stands in for a structural fix such as a cycle's."""

import ast
import sys

import pytest

from tests.common.repo import REPO_ROOT

_ROOTS = ("halo", "scripts", "tests/common")
_FIRST_PARTY = frozenset({"halo", "scripts", "tests"})
_TYPE_CHECKING_GUARDS = ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _function_local_imports(tree: ast.Module):
    """Each import inside a function or class body, an ``if TYPE_CHECKING:`` block excepted."""

    def walk(node, local):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and ast.unparse(child.test) in _TYPE_CHECKING_GUARDS:
                continue
            if isinstance(child, (ast.Import, ast.ImportFrom)) and local:
                yield child
            yield from walk(child, local or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))

    yield from walk(tree, False)


def _never_absent_imports(source: str) -> list[str]:
    """Each function-local import of a first-party or standard-library module, as ``"line N: <module>"``."""
    found = []
    for node in _function_local_imports(ast.parse(source)):
        modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom) and node.level:
            modules = [f"{'.' * node.level}{node.module or ''}"]
        for module in modules:
            top = module.split(".")[0]
            if module.startswith(".") or top in _FIRST_PARTY or top in sys.stdlib_module_names:
                found.append(f"line {node.lineno}: {module}")
    return found


_FILES = sorted(path for root in _ROOTS for path in (REPO_ROOT / root).rglob("*.py"))


def test_the_sweep_sees_every_root():
    swept = {root for root in _ROOTS if any(path.is_relative_to(REPO_ROOT / root) for path in _FILES)}
    assert swept == set(_ROOTS), f"the sweep lost {sorted(set(_ROOTS) - swept)}"


def test_every_function_local_import_loads_an_optional_dependency():
    offending = {
        str(path.relative_to(REPO_ROOT)): found
        for path in _FILES
        if (found := _never_absent_imports(path.read_text(encoding="utf-8")))
    }
    assert not offending, (
        f"{offending}: import a first-party or standard-library module at the top of the module. A cycle is fixed "
        "structurally: move the shared symbol to a lower module."
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def f():\n    from halo.env import env_flag\n", ["line 2: halo.env"]),
        ("def f():\n    import json\n", ["line 2: json"]),
        ("class C:\n    def f(self):\n        from . import sibling\n", ["line 3: ."]),
        ("def f():\n    import deep_ep\n", []),
        ("def f():\n    from flash_attn.cute import flash_attn_func\n", []),
        ("import json\n", []),
        ("def f():\n    if TYPE_CHECKING:\n        from halo.env import env_flag\n", []),
    ],
)
def test_each_never_absent_local_import_is_flagged(source, expected):
    assert _never_absent_imports(source) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
