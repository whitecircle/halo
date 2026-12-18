"""What the reference kit records of the code and data a launch ran: the head's state, the kit fingerprint and the
files it covers, the base tree's export and its changes, each length's data sha256, and git told to trust the
checkout."""

import hashlib
import importlib.machinery
import importlib.util
import os
import py_compile
import site
import sys
import sysconfig
from pathlib import Path

import pytest

from scripts.benchmarks.reference import provenance
from scripts.benchmarks.reference.rows import REPO_ROOT, data_dir
from tests.common.sample_tree import spelled
from tests.cpu.benchmarks.reference_stand_ins import _bytecode_cache, _git, _row


def test_an_interrupted_base_export_is_never_taken_for_the_tree(tmp_path, monkeypatch):
    destination = tmp_path / "trees" / "abc"

    def interrupted(repo, commit, target):
        target.mkdir(parents=True)
        (target / "half.py").write_text("")
        raise KeyboardInterrupt

    monkeypatch.setattr(provenance, "export_tree", interrupted)
    with pytest.raises(KeyboardInterrupt):
        provenance.create_base_tree(tmp_path, "abc", destination)
    assert not destination.exists()

    def complete(repo, commit, target):
        assert not (target / "half.py").exists()
        target.mkdir(parents=True)
        (target / "whole.py").write_text("")
        return target

    monkeypatch.setattr(provenance, "export_tree", complete)
    assert (provenance.create_base_tree(tmp_path, "abc", destination) / "whole.py").is_file()
    assert not destination.with_name("abc.partial").exists()


def test_require_data_recomputes_each_lengths_sha256(tmp_path):
    canonical = data_dir(tmp_path, "r", 1024) / "canonical.jsonl"
    with pytest.raises(FileNotFoundError, match="is not built"):
        provenance.require_data(tmp_path, _row(), [1024])
    canonical.parent.mkdir(parents=True)
    canonical.write_text('{"row": 0}\n')
    sha = hashlib.sha256(canonical.read_bytes()).hexdigest()
    canonical.with_suffix(".jsonl.sha256").write_text(f"{sha}  canonical.jsonl\n")
    assert provenance.require_data(tmp_path, _row(), [1024]) == {"1024": sha}
    canonical.write_text('{"row": 1}\n')
    with pytest.raises(ValueError, match="rebuild"):
        provenance.require_data(tmp_path, _row(), [1024])


def test_head_state_sees_edits_and_new_files_but_not_the_drivers_own_directories(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "kit.py").write_text("A = 1\n")
    _git(repo, "add", "kit.py")
    _git(repo, "commit", "-qm", "base")
    clean = provenance.head_state(repo, exclude=[repo / "scratch"])
    assert not clean["modified"]
    (repo / "scratch").mkdir()
    (repo / "scratch" / "result.json").write_text("{}")
    assert provenance.head_state(repo, exclude=[repo / "scratch"]) == clean
    (repo / "new_module.py").write_text("")
    added = provenance.head_state(repo, exclude=[repo / "scratch"])
    assert added["modified"] and added != clean
    (repo / "new_module.py").write_text("B = 2\n")
    assert provenance.head_state(repo, exclude=[repo / "scratch"]) != added
    (repo / "new_module.py").unlink()
    (repo / "kit.py").write_text("A = 2\n")
    assert provenance.head_state(repo, exclude=[repo / "scratch"])["changes_sha256"] != clean["changes_sha256"]


def test_kit_fingerprint_marks_a_file_that_differs_from_the_base(tmp_path):
    head, base = tmp_path / "head", tmp_path / "base"
    for tree, text in ((head, "B = 2\n"), (base, "B = 1\n")):
        tree.mkdir()
        (tree / "same.py").write_text("A = 1\n")
        (tree / "edited.py").write_text(text)
    kit = provenance.kit_fingerprint(head, base, ["same.py", "edited.py", "absent.py"])
    assert kit["same.py"]["head"] == kit["same.py"]["base"] is not None
    assert kit["edited.py"]["head"] != kit["edited.py"]["base"]
    assert kit["absent.py"] == {"head": None, "base": None}


def test_directory_changes_name_every_added_changed_or_missing_file_and_link(tmp_path):
    site, other = tmp_path / "site", tmp_path / "other"
    (site / "package").mkdir(parents=True)
    other.mkdir()
    (site / "package" / "__init__.py").write_text("x = 1\n")
    (site / "kept.py").write_text("")
    (site / "linked").symlink_to(other)
    (other / "behind_the_link.py").write_text("")
    # An old stamp: a rewrite of the same size inside one filesystem timestamp tick would keep the stat.
    os.utime(site / "package" / "__init__.py", (1, 1))
    recorded = provenance.directory_stats([site])
    assert sorted(recorded) == sorted(str(site / name) for name in ("package/__init__.py", "kept.py", "linked"))
    assert provenance.directory_changes(recorded, [site]) == []
    (site / "zz.pth").write_text("import os\n")
    (site / "package" / "__init__.py").write_text("x = 2\n")
    (site / "kept.py").unlink()
    (other / "unseen.py").write_text("")
    assert provenance.directory_changes(recorded, [site]) == [
        f"{site}/kept.py: missing",
        f"{site}/package/__init__.py: changed",
        f"{site}/zz.pth: added",
    ]


@pytest.mark.parametrize("optimize", [-1, 1])
def test_bytecode_its_source_compiles_to_is_no_change_and_other_bytecode_under_its_name_is(tmp_path, optimize):
    site = tmp_path / "site"
    (site / "package").mkdir(parents=True)
    module = site / "package" / "module.py"
    module.write_text("def f():\n    return 'source'\n")
    recorded = provenance.directory_stats([site])
    cache = importlib.util.cache_from_source(str(module), optimization="" if optimize == -1 else optimize)
    py_compile.compile(str(module), cfile=cache, optimize=optimize)
    assert provenance.directory_changes(recorded, [site]) == [], "what importing the module with bytecode on writes"
    other = tmp_path / "other.py"
    other.write_text("def f():\n    return 'planted'\n")
    py_compile.compile(str(other), cfile=cache, optimize=optimize)
    assert provenance.directory_changes(recorded, [site]) == [f"{cache}: added"]
    Path(cache).write_bytes(b"garbage")
    assert provenance.directory_changes(recorded, [site]) == [f"{cache}: added"]
    orphan = site / "package" / "__pycache__" / f"gone.{sys.implementation.cache_tag}.pyc"
    orphan.write_bytes(b"")
    assert f"{orphan}: added" in provenance.directory_changes(recorded, [site]), "bytecode with no source beside it"
    # Names the import system never reads: pytest's rewritten module, another interpreter's, an atomic write's temp.
    for name in (
        f"module.{sys.implementation.cache_tag}-pytest-9.0.3.pyc",
        "module.cpython-310.pyc",
        "module.pyc.1234",
    ):
        (site / "package" / "__pycache__" / name).write_bytes(b"other code")
    assert len(provenance.directory_changes(recorded, [site])) == 2


def test_every_other_file_a_launch_adds_or_changes_is_a_change(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "module.py").write_text("x = 1\n")
    os.utime(site / "module.py", (1, 1))  # a same-size rewrite inside one timestamp tick would keep the stat
    recorded = provenance.directory_stats([site])
    (site / "zz.pth").write_text("import module\n")
    (site / "module.py").write_text("x = 2\n")
    (site / "_fast.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF")
    (site / "module.pyc").write_bytes(b"")  # outside __pycache__, Python imports it as a module of its own
    assert provenance.directory_changes(recorded, [site]) == [
        f"{site}/_fast.cpython-312-x86_64-linux-gnu.so: added",
        f"{site}/module.py: changed",
        f"{site}/module.pyc: added",
        f"{site}/zz.pth: added",
    ]


def test_the_interpreters_directories_hold_its_site_directories_and_standard_library():
    directories = provenance.interpreter_directories()
    for name in (*site.getsitepackages(), sysconfig.get_paths()["stdlib"]):
        if Path(name).is_dir():
            assert any(Path(name).resolve().is_relative_to(directory) for directory in directories), name
    assert len(directories) == len(set(directories))


def test_tree_changes_name_every_changed_or_missing_file_and_every_added_importable_one(tmp_path):
    (tmp_path / "pkg").mkdir()
    for name in ("a.py", "b.py", "c.yaml"):
        (tmp_path / "pkg" / name).write_text(name)
    exported = provenance.tree_file_digests(tmp_path)
    (tmp_path / "run.log").write_text("")
    assert provenance.tree_changes(tmp_path, exported) == []
    (tmp_path / "pkg" / "a.py").write_text("changed")
    (tmp_path / "pkg" / "c.yaml").unlink()
    (tmp_path / "sitecustomize.py").write_text("")
    (tmp_path / "hook.pth").write_text("")
    # A link to a package imports like the package, and the walk does not follow it.
    (tmp_path / "json").symlink_to(tmp_path / "pkg", target_is_directory=True)
    # No launch writes bytecode, so a cached module in the tree was planted, and Python would load it.
    (tmp_path / "pkg" / "__pycache__").mkdir()
    (tmp_path / "pkg" / "__pycache__" / "b.cpython-312.pyc").write_text("")
    assert provenance.tree_changes(tmp_path, exported) == [
        "hook.pth: added",
        "json: added",
        "pkg/__pycache__/b.cpython-312.pyc: added",
        "pkg/a.py: changed",
        "pkg/c.yaml: missing",
        "sitecustomize.py: added",
    ]


def test_a_base_needs_every_kit_module_and_the_tree_helpers():
    assert [Path(path).name for path in provenance.REQUIRED_KIT_FILES] == [
        *("compare.py", "rows.py", "provenance.py", "host.py", "launching.py", "judging.py", "recording.py"),
        "data.py",
        *("canonical.py", "preference_data.py", "labelled_data.py", "rollouts.py", "preparation.py", "rl_metrics.py"),
        *("rows.yaml", "revisions.py", "ports.py", "repo.py"),
    ]
    assert [path for path in provenance.REQUIRED_KIT_FILES if not (REPO_ROOT / path).is_file()] == []


def test_the_kit_fingerprint_covers_every_file_under_the_kit_directory_of_either_tree(tmp_path):
    head, base = tmp_path / "head", tmp_path / "base"
    for tree in (head, base):
        (tree / provenance.KIT_PATH / "configs").mkdir(parents=True)
        (tree / provenance.KIT_PATH / "compare.py").write_text("")
    (head / provenance.KIT_PATH / "configs" / "row.yaml").write_text("")
    (head / provenance.KIT_PATH / "json.py").write_text("")
    (base / provenance.KIT_PATH / "removed.py").write_text("")
    (head / provenance.KIT_PATH / "__pycache__").mkdir()
    (head / provenance.KIT_PATH / "__pycache__" / "compare.cpython-312.pyc").write_text("")
    # Python imports a package through a link beside the kit's scripts, which holds no file of its own.
    (tmp_path / "package").mkdir()
    (tmp_path / "package" / "__init__.py").write_text("")
    (head / provenance.KIT_PATH / "platform").symlink_to(tmp_path / "package", target_is_directory=True)
    kit = f"{provenance.KIT_PATH}/"
    files = provenance.kit_files(head, base)
    assert files == [
        *(f"{kit}{name}" for name in ("compare.py", "configs/row.yaml", "json.py", "platform", "removed.py")),
        *provenance.KIT_HELPERS,
    ]
    fingerprint = provenance.kit_fingerprint(head, base, files)
    linked = fingerprint[f"{kit}platform"]
    assert linked["base"] is None and linked["head"] is not None
    shipped = provenance.kit_files(REPO_ROOT)
    assert set(provenance.REQUIRED_KIT_FILES) <= set(shipped)
    assert f"{kit}configs/preparation-fineweb-edu.yaml" in shipped


def test_the_kit_fingerprint_covers_every_file_python_imports_a_package_above_the_kit_or_a_helper_from(tmp_path):
    """The driver imports the kit as scripts.benchmarks.reference, whose directories hold no __init__.py, and its
    helpers from the tests package. A module beside a namespace directory takes its place, and a package directory or
    an extension module takes that of a .py file, under any suffix Python imports: one the head adds runs its code in
    the driver before any launch."""
    head, base = tmp_path / "head", tmp_path / "base"
    for tree in (head, base):
        (tree / provenance.KIT_PATH).mkdir(parents=True)
        (tree / "tests" / "common" / "equivalence").mkdir(parents=True)
        for path in ("tests/__init__.py", "tests/common/__init__.py", *provenance.KIT_HELPERS):
            (tree / path).write_text("")
    extension = importlib.machinery.EXTENSION_SUFFIXES[0]
    stand_ins = [
        spelled(path)
        for path in (
            "$scripts.py",
            "$scripts/__init__.pyc",
            "$scripts/benchmarks.pyc",
            f"$scripts/benchmarks/reference{extension}",
            f"$tests/__init__{extension}",
            "$tests/common/repo/__init__.py",
        )
    ]
    others = [spelled(path) for path in ("$scripts/cli_arguments.py", "$scripts.txt", "$tests/common/reporting.py")]
    for path in (*stand_ins, *others):
        (head / path).parent.mkdir(parents=True, exist_ok=True)
        (head / path).write_text("import os\n")
    files = provenance.kit_files(head, base)
    assert set(stand_ins) <= set(files)
    assert set(others).isdisjoint(files)
    fingerprint = provenance.kit_fingerprint(head, base, files)
    assert [path for path, sha in fingerprint.items() if sha["head"] != sha["base"]] == sorted(stand_ins)
    assert fingerprint["tests/__init__.py"]["head"] == fingerprint["tests/__init__.py"]["base"] is not None


def test_the_kit_fingerprint_covers_a_bytecode_cache_python_would_run_with_other_code_in_place_of_a_kit_file(tmp_path):
    """Python runs a cache whose header matches its source without reading the source, and an unchecked hash-based
    one without either, so one the head commits beside a kit file can run other code in the driver; the base, a fresh
    export, holds none. A cache Python would not read, or one holding what its source compiles to, as the driver's own
    imports and a test run write, leaves the kit as it is."""
    head, base = tmp_path / "head", tmp_path / "base"
    module = f"{provenance.KIT_PATH}/judging.py"
    sources = ("tests/__init__.py", "tests/common/__init__.py", *provenance.KIT_HELPERS, module)
    for tree in (head, base):
        (tree / provenance.KIT_PATH).mkdir(parents=True)
        (tree / "tests" / "common" / "equivalence").mkdir(parents=True)
        for path in sources:
            (tree / path).write_text("VALUE = 1\n")
    run = [
        _bytecode_cache(head / "tests" / "common" / "repo.py", "VALUE = 2\n", 0b11),
        _bytecode_cache(head / "tests" / "__init__.py", "VALUE = 1\n", 0b01),
        _bytecode_cache(head / module, "VALUE = 2\n", 0),
    ]
    stale = _bytecode_cache(head / "tests" / "common" / "ports.py", "VALUE = 2\n", 0)
    os.utime(head / "tests" / "common" / "ports.py", (1, 1))
    faithful = Path(py_compile.compile(str(head / "tests" / "common" / "equivalence" / "revisions.py"), doraise=True))
    unread = Path(importlib.util.cache_from_source(head / "tests" / "common" / "__init__.py"))
    unread = unread.with_name(f"{unread.stem}-pytest-8.3.4.pyc")
    unread.write_bytes(b"not bytecode")
    files = provenance.kit_files(head, base)
    fingerprint = provenance.kit_fingerprint(head, base, files)
    added = sorted(cache.relative_to(head).as_posix() for cache in run)
    assert [path for path, sha in fingerprint.items() if sha["head"] != sha["base"]] == added
    assert all(fingerprint[path]["base"] is None for path in added)
    assert {cache.relative_to(head).as_posix() for cache in (stale, faithful, unread)}.isdisjoint(files)


def test_git_is_told_once_to_trust_the_checkout(monkeypatch, tmp_path):
    for name in [name for name in os.environ if name.startswith("GIT_CONFIG_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.pager")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "cat")
    provenance.ensure_git_trusts_checkout(tmp_path)
    provenance.ensure_git_trusts_checkout(tmp_path)
    assert os.environ["GIT_CONFIG_COUNT"] == "2" and os.environ["GIT_CONFIG_KEY_0"] == "core.pager"
    assert (os.environ["GIT_CONFIG_KEY_1"], os.environ["GIT_CONFIG_VALUE_1"]) == ("safe.directory", str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
