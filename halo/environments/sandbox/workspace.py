"""A program's working directory, as seen by the side that runs the program. The program owns the directory and is
not trusted, so nothing here follows a link, blocks on a FIFO, recurses, or raises on what the program left behind.
Standard library only."""

import contextlib
import errno
import os
import stat
from dataclasses import dataclass
from typing import NamedTuple

_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_NOT_A_REGULAR_FILE = (errno.ELOOP, errno.EISDIR, errno.ENXIO)
# How reading an entry of a program's tree, or listing one of its directories, fails because of what the program did:
# the entry was removed (ESTALE on NFS), replaced, or changed in mode (EACCES) or extended attributes (ENODATA) while
# the walk read it; it is nested past PATH_MAX; or it holds more extended attribute names than listxattr returns.
_PROGRAM_CAUSED = (
    errno.ENOENT,
    errno.ESTALE,
    errno.ENOTDIR,
    errno.ELOOP,
    errno.EACCES,
    errno.ENODATA,
    errno.ENAMETOOLONG,
    errno.E2BIG,
)


class SessionPathError(ValueError):
    """A session path that is a link, is not a regular file, or leaves the working directory."""


class Owner(NamedTuple):
    uid: int
    gid: int


class Stamp(NamedTuple):
    """An entry's file type, inode and change time: lstat, so a link is a link, and a change time no unprivileged
    process can set back, so an entry rewritten in place or given an extended attribute differs too."""

    kind: int
    inode: int
    changed_ns: int


@dataclass(frozen=True)
class PreparedEntry:
    """An entry a prepare left, by path in the working directory (``""`` the directory itself), lstat'ed. A directory,
    which its program owns and may change in place, also keeps its mode, times and extended attributes (values in
    hex), which a reset gives back."""

    path: str
    kind: int
    inode: int
    changed_ns: int
    mode: int
    accessed_ns: int
    modified_ns: int
    xattrs: dict[str, str]

    @property
    def stamp(self) -> Stamp:
        return Stamp(self.kind, self.inode, self.changed_ns)

    @property
    def unlisted(self) -> bool:
        """A directory the record could not list, so it holds no entry for anything beneath it. It is told apart from a
        listed one by inode 0, which Linux filesystems give no entry."""
        return self.kind == stat.S_IFDIR and self.inode == 0


class _Identity(NamedTuple):
    device: int
    inode: int


@dataclass
class _Frame:
    identity: _Identity
    name: str
    subdirectories: list[str]


def grant_owner(name: str, bits: int, dir_fd: int | None = None) -> None:
    """Add ``bits`` to the owner permissions of a directory or regular file. An entry that refuses stays as it is."""
    # CPython reports a link that fchmodat refuses as NotImplementedError, or as ValueError under a dir_fd.
    with contextlib.suppress(OSError, NotImplementedError, ValueError):
        mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
        if (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) and mode & bits != bits:
            os.chmod(name, stat.S_IMODE(mode) | bits, dir_fd=dir_fd, follow_symlinks=False)


def _identity(fd: int) -> _Identity:
    info = os.fstat(fd)
    return _Identity(info.st_dev, info.st_ino)


def _sweep_entries(dir_fd: int, *, remove: bool) -> list[str]:
    """Restore owner access to each entry of the directory, or delete each non-directory when ``remove``.
    Returns the names of its subdirectories."""
    try:
        with os.scandir(dir_fd) as scan:
            entries = list(scan)
    except OSError:
        return []
    subdirectories = []
    for entry in entries:
        try:
            is_directory = entry.is_dir(follow_symlinks=False)
        except OSError:
            continue
        if is_directory:
            grant_owner(entry.name, stat.S_IRWXU, dir_fd)
            subdirectories.append(entry.name)
        elif remove:
            with contextlib.suppress(OSError):
                os.unlink(entry.name, dir_fd=dir_fd)
        else:
            grant_owner(entry.name, stat.S_IRUSR | stat.S_IWUSR, dir_fd)
    return subdirectories


def walk_tree(top: str, *, remove: bool) -> None:
    """Restore owner access to ``top`` and everything under it, or delete it all when ``remove``. Never raises.

    The walk keeps one descriptor open, goes down by name without following a link, and comes back up through
    ``..``, so a tree of any depth costs no recursion and no descriptor budget. It stops where ``..`` is not the
    directory it came from, which means a process moved the tree during the walk."""
    grant_owner(top, stat.S_IRWXU)
    try:
        fd = os.open(top, _DIR_OPEN_FLAGS)
    except OSError:
        return
    try:
        path = [_Frame(_identity(fd), top, _sweep_entries(fd, remove=remove))]
        while True:
            if path[-1].subdirectories:
                name = path[-1].subdirectories.pop()
                try:
                    child = os.open(name, _DIR_OPEN_FLAGS, dir_fd=fd)
                except OSError:
                    continue
                os.close(fd)
                fd = child
                path.append(_Frame(_identity(fd), name, _sweep_entries(fd, remove=remove)))
                continue
            finished = path.pop()
            if not path:
                break
            child, fd = fd, os.open("..", _DIR_OPEN_FLAGS, dir_fd=fd)
            os.close(child)
            if _identity(fd) != path[-1].identity:
                return
            if remove:
                with contextlib.suppress(OSError):
                    os.rmdir(finished.name, dir_fd=fd)
    except OSError:
        return
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    if remove:
        with contextlib.suppress(OSError):
            os.rmdir(top)


def _stamp(path: str) -> Stamp | None:
    """None for a path that cannot be lstat'ed (gone, under a parent a program replaced by a file or a link loop, a
    name made too long): nothing a program leaves makes a reset fail."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return Stamp(stat.S_IFMT(info.st_mode), info.st_ino, info.st_ctime_ns)


def _xattrs(fd: int) -> dict[str, str]:
    """An open directory's extended attributes, values in hex; none on a filesystem without them."""
    try:
        names = os.listxattr(fd)
    except OSError as error:
        if error.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        return {}
    return {name: os.getxattr(fd, name).hex() for name in names}


def _prepared_entry(path: str, relative: str) -> PreparedEntry:
    info = os.lstat(path)
    xattrs = {}
    if stat.S_ISDIR(info.st_mode):
        fd = os.open(path, _DIR_OPEN_FLAGS)
        try:
            xattrs = _xattrs(fd)
        finally:
            os.close(fd)
    return PreparedEntry(
        path=relative,
        kind=stat.S_IFMT(info.st_mode),
        inode=info.st_ino,
        changed_ns=info.st_ctime_ns,
        mode=stat.S_IMODE(info.st_mode),
        accessed_ns=info.st_atime_ns,
        modified_ns=info.st_mtime_ns,
        xattrs=xattrs,
    )


def _unexamined_entry(relative: str, kind: int) -> PreparedEntry:
    """An entry the record could not examine: ``kind`` 0, no file type, for one it could not read, and ``S_IFDIR`` for
    a directory it could not list. Linux filesystems give no entry inode 0, so no stamp matches it: a reset removes it
    and counts it as a prepared entry that changed."""
    return PreparedEntry(
        path=relative, kind=kind, inode=0, changed_ns=0, mode=0, accessed_ns=0, modified_ns=0, xattrs={}
    )


def _examined_entry(path: str, relative: str) -> PreparedEntry:
    """The entry at ``path``, or an unexamined one when reading it fails with an errno a program can cause. Raises
    ``OSError`` for any other errno."""
    try:
        return _prepared_entry(path, relative)
    except OSError as error:
        if error.errno not in _PROGRAM_CAUSED:
            raise
        return _unexamined_entry(relative, 0)


def _restore_directory(path: str, prepared: PreparedEntry) -> None:
    """Give a prepared directory back its mode, extended attributes and times, through a descriptor that no link
    planted in its place can give."""
    fd = os.open(path, _DIR_OPEN_FLAGS)
    try:
        os.fchmod(fd, prepared.mode)
        current = _xattrs(fd)
        for name in current.keys() - prepared.xattrs.keys():
            os.removexattr(fd, name)
        for name, value in prepared.xattrs.items():
            if current.get(name) != value:
                os.setxattr(fd, name, bytes.fromhex(value))
        os.utime(fd, ns=(prepared.accessed_ns, prepared.modified_ns))
    finally:
        os.close(fd)


def _listing(directory: str) -> dict[str, int]:
    """The file type of each entry of ``directory`` by name; a link counts as a link."""
    found = {}
    for name in os.listdir(directory):
        with contextlib.suppress(FileNotFoundError):
            found[name] = stat.S_IFMT(os.lstat(os.path.join(directory, name)).st_mode)
    return found


def _remove_entries(directory: str, entries: dict[str, int]) -> None:
    for name, kind in entries.items():
        path = os.path.join(directory, name)
        if kind == stat.S_IFDIR:
            walk_tree(path, remove=True)
        else:
            # Refused right after the restore means an escaped child locked it; it stays.
            with contextlib.suppress(FileNotFoundError, PermissionError):
                os.remove(path)


def _directories_above(path: str) -> set[str]:
    """Every directory above ``path``, a relative path in the working directory."""
    found = set()
    parent = os.path.dirname(path)
    while parent:
        found.add(parent)
        parent = os.path.dirname(parent)
    return found


class Workspace:
    """The working directory at ``path``. Everything created in it is given to ``owner``, the user the program runs
    as; ``None`` when the program runs as this process's own user."""

    def __init__(self, path: str, owner: Owner | None = None):
        self.path = path
        self.owner = owner

    def hand_over(self) -> None:
        if self.owner is not None:
            os.chown(self.path, self.owner.uid, self.owner.gid, follow_symlinks=False)

    def open(self, name: str, flags: int) -> int:
        """A descriptor on the regular file ``name``. Raises :class:`SessionPathError` for anything else."""
        target = os.path.normpath(os.path.join(os.path.realpath(self.path), name))
        if os.path.realpath(target) != target:
            raise SessionPathError(f"session path {name!r} is a link or resolves outside the working directory")
        if flags & os.O_CREAT:
            self._create_directories(os.path.dirname(target))
        try:
            # O_NONBLOCK: opening a FIFO must not wait for its other end.
            fd = os.open(target, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
        except OSError as error:
            if error.errno in _NOT_A_REGULAR_FILE:
                raise SessionPathError(f"session path {name!r} is not a regular file") from error
            raise
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise SessionPathError(f"session path {name!r} is not a regular file")
        if self.owner is not None:
            os.fchown(fd, self.owner.uid, self.owner.gid)
        return fd

    def _create_directories(self, path: str) -> None:
        if os.path.isdir(path):
            return
        self._create_directories(os.path.dirname(path))
        with contextlib.suppress(FileExistsError):
            os.mkdir(path)
            if self.owner is not None:
                os.chown(path, self.owner.uid, self.owner.gid, follow_symlinks=False)

    def write(self, name: str, content: str) -> None:
        with os.fdopen(self.open(name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC), "w", encoding="utf-8") as file:
            file.write(content)

    def read(self, name: str) -> str | None:
        """The file's text, or ``None`` when ``name`` is missing or is not a regular file."""
        try:
            fd = self.open(name, os.O_RDONLY)
        except (SessionPathError, FileNotFoundError, NotADirectoryError):
            return None
        with os.fdopen(fd, encoding="utf-8", errors="replace") as file:
            return file.read()

    def files(self) -> list[str]:
        found: list[str] = []
        for directory, _subdirectories, names in os.walk(self.path):
            found.extend(os.path.relpath(os.path.join(directory, name), self.path) for name in names)
        return sorted(found)

    def record(self) -> list[PreparedEntry]:
        """Every entry, the directory itself first and each directory before what it holds, links not followed: what
        a prepare left, which the host wrote and built, so the walk is small. An entry whose read fails with an errno a
        program can cause (``_PROGRAM_CAUSED``), or a directory whose listing fails so, is recorded as changed, so a
        reset removes it and reports it gone. Raises ``OSError`` for any other errno, a host fault such as an I/O
        error, and for any error reading or listing the directory itself, which a reset cannot remove."""
        found = {"": _prepared_entry(self.path, "")}
        unlisted: list[OSError] = []
        for directory, subdirectories, names in os.walk(self.path, onerror=unlisted.append):
            for name in (*subdirectories, *names):
                path = os.path.join(directory, name)
                relative = os.path.relpath(path, self.path)
                found[relative] = _examined_entry(path, relative)
        for error in unlisted:
            relative = os.path.relpath(error.filename, self.path)
            if relative == os.curdir or error.errno not in _PROGRAM_CAUSED:
                raise error
            found[relative] = _unexamined_entry(relative, stat.S_IFDIR)
        return list(found.values())

    def reset_to(self, prepared: list[PreparedEntry], inputs: dict[str, str]) -> bool:
        """Return the directory to what :meth:`record` gave: what was added goes, at any depth of the prepared tree,
        and so does a prepared entry whose type, inode or change time differs; each prepared directory still in place
        gets its mode, extended attributes and times back. Each of ``inputs`` (content by normalized path, as
        :meth:`record` keys an entry) is written again when its recorded entry went or it lies under a directory the
        record could not list, except one at a directory above another such input, since both cannot exist; any other
        input stays as the run found it. Whether a prepared entry went, which its writer then writes again. Only
        prepared directories found in place are listed and nothing under a changed entry is looked at, so no link a
        program planted is followed and nothing it left makes this raise, short of a prepared directory given more
        extended attribute names than ``listxattr`` returns."""
        self.restore_owner_access()
        recorded = {entry.path: entry for entry in prepared}
        directories, kept = [""], {""}
        for directory in directories:  # grows with each prepared directory found in place
            parent = os.path.join(self.path, directory)
            try:
                listing = _listing(parent)
            except OSError:  # a prepared directory that cannot be listed goes, as a changed entry does
                if not directory:
                    raise
                walk_tree(parent, remove=True)
                kept.discard(directory)
                continue
            stale = {}
            for name, kind in listing.items():
                path = os.path.join(directory, name)
                was, now = recorded.get(path), _stamp(os.path.join(parent, name))
                # A directory's change time moves with its entries, which are checked one by one.
                if was is not None and was.kind == stat.S_IFDIR and now is not None and now[:2] == was.stamp[:2]:
                    directories.append(path)
                elif was is None or now != was.stamp:
                    stale[name] = kind
                    continue
                kept.add(path)
            _remove_entries(parent, stale)
        gone = recorded.keys() - kept
        unlisted = {path for path in gone if recorded[path].unlisted}
        due = {path for path in inputs if path in gone or unlisted & _directories_above(path)}
        # Of two nested inputs the lower is written: the record held a directory at the upper's path, or never saw it.
        for path in due - set().union(*map(_directories_above, due)):
            self.write(path, inputs[path])
        for path in directories:
            if path in kept:
                _restore_directory(os.path.join(self.path, path), recorded[path])
        return bool(gone)

    def clear(self) -> None:
        """Remove everything in the directory and keep the directory."""
        self.restore_owner_access()
        _remove_entries(self.path, _listing(self.path))

    def restore_owner_access(self) -> None:
        walk_tree(self.path, remove=False)

    def remove(self) -> None:
        walk_tree(self.path, remove=True)
