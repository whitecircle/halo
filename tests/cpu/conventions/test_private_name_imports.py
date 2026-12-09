"""A ``_private`` name stays in its module: no module under ``halo/`` imports one from another module, or reaches one as
``module._name`` through a module it imported (CLAUDE.md, Code style)."""

import ast

import pytest

from tests.common.repo import REPO_ROOT

_PACKAGE_ROOT = REPO_ROOT / "halo"


def _module_name(path) -> str:
    parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


_MODULES = {_module_name(path): path for path in sorted(_PACKAGE_ROOT.rglob("*.py"))}


def _is_private(name: str) -> bool:
    return name.startswith("_") and not name.endswith("__")


def _private_reaches(source: str, importer: str, modules) -> list[str]:
    """Each private name ``source`` (module ``importer``) takes from another module of its package, as
    ``"line N: ..."``."""
    package = importer.split(".")[0]
    tree = ast.parse(source)
    aliases: dict[str, str] = {}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == package:
            for alias in node.names:
                if f"{node.module}.{alias.name}" in modules:
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
                elif _is_private(alias.name) and node.module != importer:
                    found.append(f"line {node.lineno}: from {node.module} import {alias.name}")
        elif isinstance(node, ast.Import):
            aliases.update(
                {alias.asname: alias.name for alias in node.names if alias.asname and alias.name in modules}
            )
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and _is_private(node.attr)
            and isinstance(node.value, ast.Name)
            and aliases.get(node.value.id, importer) != importer
        ):
            found.append(f"line {node.lineno}: {aliases[node.value.id]}.{node.attr}")
    return found


def test_the_sweep_sees_the_package_tree():
    assert len(_MODULES) > 400, "the sweep lost the halo/ package tree"


def test_no_module_takes_another_modules_private_name():
    offending = {
        str(path.relative_to(REPO_ROOT)): found
        for importer, path in _MODULES.items()
        if (found := _private_reaches(path.read_text(encoding="utf-8"), importer, _MODULES))
    }
    assert not offending, (
        f"{offending}: a _private name stays in its module. Make the name public where other modules need it, or move "
        "the code that needs it into its module."
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("from pkg.env import _flags\n", ["line 1: from pkg.env import _flags"]),
        ("from pkg.runtime import ranks\nranks._cache\n", ["line 2: pkg.runtime.ranks._cache"]),
        ("import pkg.runtime.ranks as ranks\nranks._cache\n", ["line 2: pkg.runtime.ranks._cache"]),
        ("from pkg.env import env_flag\n", []),
        ("from pkg.sample import _own\n", []),
        ("from torch import _C\n", []),
        ("from pkg.runtime import ranks\nranks.__name__\n", []),
    ],
)
def test_each_reach_into_a_private_name_is_flagged(source, expected):
    modules = {"pkg.env", "pkg.runtime.ranks", "pkg.sample"}
    assert _private_reaches(source, "pkg.sample", modules) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
