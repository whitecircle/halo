"""The sandbox programs shipped as one file each, to a sandbox that has no ``halo`` package to import from: the program
runner Modal, Baseten and Daytona run, and the init of a bubblewrap batch jail."""

import functools
import re
from pathlib import Path

# Each program after the standard-library-only modules it uses.
PROGRAM_RUNNER_FILES = ("limits.py", "workspace.py", "runner_messages.py", "program_runner.py")
JAIL_SUPERVISOR_FILES = ("limits.py", "jail_supervisor.py")
# A module's imports of the toolkit, which the modules before it in the file define.
_HALO_IMPORT = re.compile(r"^from halo\.[\w.]+ import (\([^)]*\)|[^\n(]*)\n", re.MULTILINE)


@functools.cache
def inlined_source(files: tuple[str, ...]) -> str:
    """The sandbox modules ``files``, in order, as one file, the program last."""
    sources = [Path(__file__).with_name(name).read_text(encoding="utf-8") for name in files]
    return "\n".join(_HALO_IMPORT.sub("", source) for source in sources)
