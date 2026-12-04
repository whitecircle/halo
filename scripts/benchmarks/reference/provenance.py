"""What code and data a launch ran: a file's sha256, the state of the checkout, the kit's files in the head and the
base, the base commit's tree exported and hashed, the interpreter's own directories, a row's data checked against its
records, and git told to trust the checkout."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.machinery
import importlib.util
import json
import marshal
import os
import shutil
import site
import subprocess
import sysconfig
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath

from scripts.benchmarks.reference.rows import CANONICAL_FILE, KIT_DIR, REPO_ROOT, ROWS_FILE, data_dir, sample_path
from tests.common.equivalence.revisions import export_tree, resolve_commit

KIT_MODULES = (
    "compare.py",
    "rows.py",
    "provenance.py",
    "host.py",
    "launching.py",
    "judging.py",
    "recording.py",
    "data.py",
    "canonical.py",
    "preference_data.py",
    "labelled_data.py",
    "rollouts.py",
    "preparation.py",
    "rl_metrics.py",
)
KIT_PATH = KIT_DIR.relative_to(REPO_ROOT).as_posix()
# The helpers outside the kit's directory that build the base tree.
KIT_HELPERS = ("tests/common/equivalence/revisions.py", "tests/common/ports.py", "tests/common/repo.py")
# The modules the driver imports outside the kit's directory, as paths without a suffix: the packages above the kit's
# directory and its helpers, which its imports run first, the kit's own package, and the helpers.
KIT_IMPORTED_MODULES = tuple(
    sorted(
        {
            module.as_posix()
            for path in (KIT_PATH, *KIT_HELPERS)
            for module in (PurePosixPath(path).with_suffix(""), *PurePosixPath(path).parents)
            if module != PurePosixPath(".")
        }
    )
)
# What a base commit must hold to be measured: the kit's modules and rows, and its helpers.
REQUIRED_KIT_FILES = (*(f"{KIT_PATH}/{name}" for name in (*KIT_MODULES, ROWS_FILE.name)), *KIT_HELPERS)


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def ensure_git_trusts_checkout(repo: Path) -> None:
    """Make git, in this process and every launch it starts, accept ``repo`` when another user owns it (a checkout
    mounted into a container), through git's command-scope configuration in the environment."""
    count = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    trusted = {
        os.environ.get(f"GIT_CONFIG_VALUE_{i}")
        for i in range(count)
        if os.environ.get(f"GIT_CONFIG_KEY_{i}") == "safe.directory"
    }
    if str(repo) in trusted:
        return
    os.environ[f"GIT_CONFIG_KEY_{count}"], os.environ[f"GIT_CONFIG_VALUE_{count}"] = "safe.directory", str(repo)
    os.environ["GIT_CONFIG_COUNT"] = str(count + 1)


def _git(repo: Path, *args: str) -> bytes:
    # git's own error reaches the terminal, so a refusal (an unsafe directory, say) names its remedy.
    return subprocess.run(["git", *args], cwd=repo, stdout=subprocess.PIPE, check=True).stdout


def _is_within(path: Path, directory: Path) -> bool:
    return path.resolve().is_relative_to(directory.resolve())


def head_state(repo: Path, exclude: Sequence[Path] = ()) -> dict:
    """The checkout's commit, and a sha256 over what it holds beyond it: the diff against HEAD and every untracked,
    not ignored file outside ``exclude`` (the driver's scratch and result directories)."""
    changes = hashlib.sha256(diff := _git(repo, "diff", "HEAD", "--binary"))
    listed = _git(repo, "ls-files", "--others", "--exclude-standard", "-z").decode().split("\0")
    untracked = sorted(path for path in listed if path and not any(_is_within(repo / path, d) for d in exclude))
    for path in untracked:
        changes.update(f"\0{path}\0{file_sha256(repo / path)}".encode())
    return {
        "commit": resolve_commit(repo, "HEAD"),
        "modified": bool(diff or untracked),
        "changes_sha256": changes.hexdigest(),
    }


def entry_sha256(path: Path) -> str | None:
    """:func:`file_sha256` of a file, or for a symbolic link the sha256 of the path it names: Python imports a module
    or package through a link, and a link to a directory holds no file the walk would reach."""
    if path.is_symlink():
        return hashlib.sha256(b"symlink\0" + os.readlink(path).encode()).hexdigest()
    return file_sha256(path)


def _tree_entries(directory: Path) -> list[Path]:
    """Every file and symbolic link under ``directory``, links to directories included and not followed."""
    return sorted(path for path in directory.rglob("*") if path.is_file() or path.is_symlink())


def _imported_module_files(tree: Path) -> set[str]:
    """The files and links of ``tree`` Python could import a module of :data:`KIT_IMPORTED_MODULES` from: the module or
    its package's ``__init__``, under every suffix Python imports (source, bytecode, extension modules). A module takes
    the place of a namespace directory beside it, and a package or an extension module that of a ``.py`` file, so one
    the head adds runs its code in the driver, before any launch."""
    return {
        f"{module}{name}"
        for module in KIT_IMPORTED_MODULES
        for suffix in importlib.machinery.all_suffixes()
        for name in (suffix, f"/__init__{suffix}")
        if os.path.lexists(tree / f"{module}{name}")
    }


@functools.cache
def _compiled_source(source: str, size: int, mtime_ns: int, optimize: int):
    """The code object compiling ``source`` gives at ``optimize``, as the import system compiles a module; None when it
    does not compile. ``size`` and ``mtime_ns`` key the cache to the source's state."""
    try:
        return compile(Path(source).read_bytes(), source, "exec", dont_inherit=True, optimize=optimize)
    except (OSError, SyntaxError, ValueError):
        return None


def _cache_runs_other_code(source: Path, cache: Path) -> bool:
    """Whether importing ``source`` would run ``cache``, its bytecode cache, holding code objects other than ``source``
    compiles to, or an unchecked hash-based cache, which Python runs without reading the source. A checked hash-based
    cache counts whatever hash it holds, as ``--check-hash-based-pycs never`` runs it unchecked; a timestamp cache
    counts only while its header names the source's modification time and size."""
    try:
        data, stat = cache.read_bytes(), source.stat()
    except OSError:  # no cache
        return False
    flags = int.from_bytes(data[4:8], "little")
    if data[:4] != importlib.util.MAGIC_NUMBER or len(data) < 16 or flags & ~0b11:
        return False  # Python compiles the source instead
    if flags == 0b01:
        return True
    timestamp = b"".join((value & 0xFFFFFFFF).to_bytes(4, "little") for value in (int(stat.st_mtime), stat.st_size))
    if not flags & 0b01 and data[8:16] != timestamp:
        return False  # stale, so Python compiles the source instead
    try:
        return marshal.loads(data[16:]) != _compiled_source(str(source), stat.st_size, stat.st_mtime_ns, -1)
    except (EOFError, TypeError, ValueError):
        return True


def _caches_running_other_code(tree: Path, files: Iterable[str]) -> set[str]:
    """The bytecode caches of ``tree`` importing a ``.py`` file of ``files`` would run in its place with other code
    (:func:`_cache_runs_other_code`), by path relative to ``tree``. Under a pycache prefix Python reads none of them."""
    caches = set()
    for path in files:
        source = tree / path
        if path.endswith(".py") and source.is_file():
            cache = Path(importlib.util.cache_from_source(source))
            if cache.is_relative_to(tree) and _cache_runs_other_code(source, cache):
                caches.add(cache.relative_to(tree).as_posix())
    return caches


def kit_files(*trees: Path) -> list[str]:
    """Every file and link under the kit's directory in any of ``trees`` (:func:`_tree_entries`), every file Python
    could import the modules the driver imports outside it from (:func:`_imported_module_files`), and
    :data:`KIT_HELPERS`, by path relative to the tree. Each side launches its own tree's copy of the kit's scripts, and
    Python finds a module beside a script before the standard library's, so an entry added there changes what that side
    runs. A bytecode cache of one of those counts only when importing it would run other code from the cache
    (:func:`_caches_running_other_code`): importing the kit writes caches into the head's directory."""
    found = {
        path.relative_to(tree).as_posix()
        for tree in trees
        for path in _tree_entries(tree / KIT_PATH)
        if "__pycache__" not in path.parts
    }
    found |= {path for tree in trees for path in _imported_module_files(tree)}
    found |= {path for tree in trees for path in _caches_running_other_code(tree, found | set(KIT_HELPERS))}
    return [*sorted(found - set(KIT_HELPERS)), *KIT_HELPERS]


def kit_fingerprint(head: Path, base: Path, files: Sequence[str]) -> dict[str, dict[str, str | None]]:
    """Per kit file or link, its sha256 in the head and in the base tree (:func:`entry_sha256`; None where a tree
    lacks it)."""
    return {path: {"head": entry_sha256(head / path), "base": entry_sha256(base / path)} for path in files}


def tree_file_digests(tree: Path) -> dict[str, str]:
    """The sha256 of every file and link under ``tree`` (:func:`_tree_entries`, :func:`entry_sha256`) by its relative
    path, Python's bytecode caches included: no launch writes bytecode, so any a tree holds was planted there, and
    Python would load it."""
    return {path.relative_to(tree).as_posix(): entry_sha256(path) for path in _tree_entries(tree)}


def _tree_record(tree: Path) -> Path:
    return tree.with_name(f"{tree.name}.files.json")


def tree_changes(tree: Path, exported: Mapping[str, str]) -> list[str]:
    """The files and links of ``tree`` that differ from ``exported`` (:func:`tree_file_digests`): changed, missing, or
    added where Python could import them, bytecode and links included; a launch may leave caches and logs in its working
    directory."""
    now = tree_file_digests(tree)
    return [
        f"{path}: {'added' if path not in exported else 'missing' if path not in now else 'changed'}"
        for path in sorted(exported.keys() | now.keys())
        if exported.get(path) != now.get(path)
        and (path in exported or path.endswith((".py", ".pyc", ".pth", ".so")) or (tree / path).is_symlink())
    ]


def interpreter_directories() -> list[Path]:
    """The directories every launch imports from besides its tree: the standard library and the site directories
    (``site.getsitepackages()`` and the user site), each that exists, once."""
    paths = sysconfig.get_paths()
    found: list[Path] = []
    for name in sorted({paths["stdlib"], paths["platstdlib"], *site.getsitepackages(), site.getusersitepackages()}):
        directory = Path(name).resolve()
        if directory.is_dir() and not any(directory.is_relative_to(other) for other in found):
            found.append(directory)
    return found


def directory_stats(directories: Sequence[Path]) -> dict[str, tuple[int, int]]:
    """The size and modification time in nanoseconds of every file and symbolic link under ``directories``, links to
    directories included and not followed, by path. A stat rather than a hash keeps a walk of the site directories
    short: a write moves a file's modification time, and only a writer that sets it back on a file of the same size
    escapes it."""
    stats = {}
    for directory in directories:
        for parent, folders, files in os.walk(directory):
            for name in (*files, *(folder for folder in folders if os.path.islink(os.path.join(parent, folder)))):
                path = os.path.join(parent, name)
                with contextlib.suppress(FileNotFoundError):  # removed during the walk
                    entry = os.lstat(path)
                    stats[path] = (entry.st_size, entry.st_mtime_ns)
    return stats


def _is_inert_bytecode(path: str) -> bool:
    """Whether ``path``, a file of a ``__pycache__`` directory, cannot change what an import runs. The import system
    reads only ``<module>.<cache tag>.pyc`` and its ``.opt-<n>`` forms, and only beside the module's source, so another
    name is never read: pytest's rewritten modules, another interpreter's tag, a temporary file of an atomic write. A
    file it reads must hold the code compiling the source gives, as any process that imports the module with bytecode
    on writes it: Python loads a cached file whose header matches the source without reading its code."""
    cached = Path(path)
    source = cached.parent.parent / f"{cached.name.split('.')[0]}.py"
    read = {Path(importlib.util.cache_from_source(str(source), optimization=level)).name for level in ("", 1, 2)}
    if cached.name not in read:
        return True
    try:
        data, stat = cached.read_bytes(), source.stat()
    except OSError:  # no source beside it
        return False
    level = next((int(part[4:]) for part in cached.name.split(".") if part.startswith("opt-")), 0)
    compiled = _compiled_source(str(source), stat.st_size, stat.st_mtime_ns, level)
    if compiled is None or data[:4] != importlib.util.MAGIC_NUMBER:
        return False
    try:
        return marshal.loads(data[16:]) == compiled
    except (EOFError, TypeError, ValueError):
        return False


def directory_changes(recorded: Mapping[str, tuple[int, int]], directories: Sequence[Path]) -> list[str]:
    """The files and links under ``directories`` added, missing or changed since ``recorded``
    (:func:`directory_stats`), but for a file of a ``__pycache__`` directory that cannot change what an import runs
    (:func:`_is_inert_bytecode`) and a file added and gone again by the time it is read."""
    now = directory_stats(directories)
    changes = []
    for path in sorted(recorded.keys() | now.keys()):
        if recorded.get(path) == now.get(path):
            continue
        if path in now and not os.path.lexists(path) and path not in recorded:
            continue
        if path in now and "__pycache__" in Path(path).parts and _is_inert_bytecode(path):
            continue
        changes.append(f"{path}: {'added' if path not in recorded else 'missing' if path not in now else 'changed'}")
    return changes


def create_base_tree(repo: Path, commit: str, destination: Path) -> Path:
    """``commit``'s files at ``destination``, exported under a temporary name and renamed once complete, so an
    interrupted export is never taken for the tree, with the sha256 of every file recorded beside it. A tree that
    exists is reused only while it matches that record; one that does not raises SystemExit."""
    if destination.is_dir():
        record = _tree_record(destination)
        exported = json.loads(record.read_text()) if record.is_file() else {}
        if changes := tree_changes(destination, exported):
            raise SystemExit(
                f"the base tree {destination} differs from its export in {', '.join(changes[:10])}: delete it and "
                f"{_tree_record(destination)} and run again"
            )
        return destination
    partial = destination.with_name(destination.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    export_tree(repo, commit, partial)
    _tree_record(destination).write_text(json.dumps(tree_file_digests(partial), indent=0))
    partial.rename(destination)
    return destination


def _require_sample(root: Path, row: Mapping) -> dict[str, str]:
    """A preparation row's text sample: the ``.sha256`` record ``preparation.py fetch`` wrote names the row's repo,
    revision, file, row count and text sha256, and the file's sha256 is recomputed and held to it. A missing file
    raises FileNotFoundError, any difference ValueError."""
    build = f"python scripts/benchmarks/reference/compare.py data {row['id']}"
    sample = sample_path(root, row)
    record_file = sample.with_name(f"{sample.name}.sha256")
    if not sample.is_file() or not record_file.is_file():
        raise FileNotFoundError(f"{sample} is not fetched: run `{build}`")
    record, dataset = json.loads(record_file.read_text()), row["dataset"]
    pinned = {"repo": dataset["id"], **{key: dataset[key] for key in ("revision", "file", "rows", "text_sha256")}}
    if (fetched := {key: record.get(key) for key in pinned}) != pinned:
        raise ValueError(f"{sample} was fetched as {fetched}, the row pins {pinned}: delete it and run `{build}`")
    if (actual := file_sha256(sample)) != record.get("file_sha256"):
        raise ValueError(f"{sample} has sha256 {actual}, its record says {record.get('file_sha256')}: delete it")
    return {"text_sha256": record["text_sha256"], "file_sha256": actual}


def require_data(root: Path, row: Mapping, lengths: Sequence[int]) -> dict[str, str]:
    """The sha256 of the row's canonical rows at each length, recomputed and held to the ``.sha256`` file ``data.py``
    wrote beside them and to the dataset's pinned ``sha256`` where the row pins one, or a preparation row's verified
    text sample (:func:`_require_sample`); a missing file raises FileNotFoundError, a different sha256 ValueError."""
    if row["launcher"] == "preparation":
        return _require_sample(root, row)
    build = f"python scripts/benchmarks/reference/compare.py data {row['id']}"
    pinned = row["dataset"].get("sha256")
    shas = {}
    for seq in lengths:
        canonical = data_dir(root, row["id"], seq) / CANONICAL_FILE
        recorded = canonical.with_suffix(".jsonl.sha256")
        if not canonical.is_file() or not recorded.is_file():
            raise FileNotFoundError(f"{canonical} is not built: run `{build}`")
        expected, actual = recorded.read_text().split()[:1], file_sha256(canonical)
        if expected != [actual]:
            raise ValueError(
                f"{canonical} has sha256 {actual}, its .sha256 file says {expected}: rebuild with `{build}`"
            )
        if pinned is not None and actual != pinned:
            raise ValueError(
                f"{canonical} has sha256 {actual} and the row pins {pinned}: the source or the kit that built it "
                f"differs from the row's; delete {canonical.parent} and rebuild with `{build}`"
            )
        shas[str(seq)] = actual
    return shas
