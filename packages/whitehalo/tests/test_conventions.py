"""Static AST, quarantine, license-sync, and public API strictness guards for ``whitehalo``."""

from __future__ import annotations

import ast
import inspect
import tomllib
from pathlib import Path

from whitehalo import api
from whitehalo._catalog import QUARANTINE_DAYS

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PACKAGE_ROOT / "src" / "whitehalo"
TESTS_ROOT = PACKAGE_ROOT / "tests"
REPO_ROOT = PACKAGE_ROOT.parents[1]

_FORBIDDEN_IMPORTS = frozenset(
    {
        "typing",
        "json",
        "torch",
        "transformers",
        "trl",
        "accelerate",
        "halo",
        "typer",
        "click",
        "pydantic",
    }
)


def _all_python_files() -> list[Path]:
    return sorted([*SRC_ROOT.rglob("*.py"), *TESTS_ROOT.rglob("*.py")])


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_no_forbidden_imports_anywhere() -> None:
    """Enforce zero ``typing``, zero ``json``, and zero ML/heavy-CLI imports across ``whitehalo``."""
    violations: list[str] = []
    for file in _all_python_files():
        bad = sorted(_imported_roots(file) & _FORBIDDEN_IMPORTS)
        if bad:
            violations.append(f"{file.relative_to(PACKAGE_ROOT)}: imports {', '.join(bad)}")
    assert not violations, "\n".join(violations)


def test_no_type_ignore_comments_in_src() -> None:
    """Every module under ``src/whitehalo`` passes strict pyright without ``type: ignore``."""
    offenders: list[str] = []
    for file in sorted(SRC_ROOT.rglob("*.py")):
        for lineno, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
            if "type: ignore" in line:
                offenders.append(f"{file.relative_to(PACKAGE_ROOT)}:{lineno}")
    assert not offenders, f"Unexpected type: ignore comments: {offenders}"


def test_public_api_has_no_untyped_dicts_or_kwargs() -> None:
    """Public ``api`` functions and ``HaloClient`` methods expose no raw ``dict`` or ``**kwargs``."""
    targets: list[tuple[str, object]] = [
        (name, getattr(api, name)) for name in api.__all__ if callable(getattr(api, name))
    ]
    for method_name, method in inspect.getmembers(api.HaloClient, predicate=inspect.isfunction):
        if not method_name.startswith("_"):
            targets.append((f"HaloClient.{method_name}", method))

    offenders: list[str] = []
    for label, fn in targets:
        if not callable(fn):
            continue
        sig = inspect.signature(fn)
        for param in sig.parameters.values():
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                offenders.append(f"{label}: uses **{param.name}")
            ann = str(param.annotation)
            if "dict[" in ann or ann == "dict" or "Any" in ann:
                offenders.append(f"{label}({param.name}: {ann})")
        ret = str(sig.return_annotation)
        if "dict[" in ret or ret == "dict" or "Any" in ret:
            offenders.append(f"{label} -> {ret}")
    assert not offenders, "\n".join(offenders)


def test_quarantine_and_publishable_pyproject() -> None:
    """``pyproject.toml`` enforces the 60-day dependency quarantine and declares zero git/local sources."""
    data = tomllib.loads((PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "whitehalo"
    assert project["requires-python"] == ">=3.12"
    assert project["license"] == "LicenseRef-Halo"

    uv_cfg = data["tool"]["uv"]
    assert uv_cfg["exclude-newer"] == f"{QUARANTINE_DAYS} days"
    assert "sources" not in uv_cfg


def test_licenses_match_monorepo_root() -> None:
    """Bundled license files stay byte-identical to the repository root copies."""
    if not (REPO_ROOT / "LICENSE").is_file():
        return
    for filename in ("LICENSE", "APACHE-2.0.txt"):
        assert (PACKAGE_ROOT / filename).read_bytes() == (REPO_ROOT / filename).read_bytes()


def test_banned_vocabulary_absent() -> None:
    """Ensure disallowed terminology does not appear in ``whitehalo`` source, tests, or README."""
    banned = "envel" + "ope"
    files = [*_all_python_files(), PACKAGE_ROOT / "README.md"]
    hits = [
        str(file.relative_to(PACKAGE_ROOT)) for file in files if banned in file.read_text(encoding="utf-8").lower()
    ]
    assert not hits, f"Found disallowed term in: {hits}"
