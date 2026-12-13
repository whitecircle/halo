"""Dry runs of the repo's ``Makefile``: the listing ``make -n`` prints, and the words bash splits its commands into."""

import shlex
import subprocess

from tests.common.repo import REPO_ROOT


def makefile_dry_run(
    *arguments: str, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """``make -n`` at the repo root on ``arguments``, its targets and ``NAME=value`` overrides."""
    return subprocess.run(
        ["make", "-n", "-C", str(REPO_ROOT), *arguments], capture_output=True, text=True, check=check, env=env
    )


def shell_commands(listing: str) -> list[list[str]]:
    """The words of each command in a ``make -n`` listing as bash splits them. The script a ``bash -lc`` runs follows
    its command as further commands, split as that inner shell splits it."""
    commands = []
    # bash drops a backslash-newline outside single quotes, so a continued recipe line is one command.
    for line in listing.replace("\\\n", "").splitlines():
        words = shlex.split(line)
        if not words:
            continue
        commands.append(words)
        for flag, script in zip(words, words[1:], strict=False):
            if flag == "-lc":
                commands.extend(shell_commands(script))
    return commands
