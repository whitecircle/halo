"""Code-contests episode drivers for CPU tests, running episodes through the native protocol's dispatch with no
subprocess or network."""

import os
import re
import shutil
import tempfile
from typing import Any, NamedTuple

from halo.environments.episodes.messages import Trajectory
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxResult
from halo.environments.tools.definitions import NativeToolCall
from tests.common.repo import REPO_ROOT
from tests.common.scratch import SCRATCH_DIR_TAG

# One hidden test the default stub run's ``X`` passes, as the env's ``answer`` context.
SINGLE_TEST_ANSWER = {"answer": {"tests": [{"input": "", "output": "X"}]}}
# What SandboxFusion answers for a program that ran to a clean exit.
FINISHED_RUN = {"status": "Success", "run_result": {"status": "Finished", "stdout": "", "return_code": 0}}
# A C++ program that echoes its input word, and on "plant" replaces its own binary with a script printing "planted",
# as a program can in a session's working directory; a step that fails exits 3 without echoing, so a test never
# passes on a replacement that did not happen.
CPP_REPLACING_ITS_BINARY = r"""#include <cstdio>
#include <iostream>
#include <string>
#include <sys/stat.h>
int main() {
    std::string word;
    std::cin >> word;
    if (word == "plant") {
        FILE* script = std::fopen("main.new", "w");
        if (script == nullptr || std::fputs("#!/bin/sh\necho planted\n", script) < 0 || std::fclose(script) != 0 ||
            chmod("main.new", 0755) != 0 || std::rename("main.new", "main") != 0) {
            return 3;
        }
    }
    std::cout << "ran " << word << std::endl;
}
"""
# A C++ program that echoes its input word and whether a file named "marker" was there ("leak") or not ("clean"),
# then leaves one, which a reset must remove before the next run.
CPP_LEAVING_A_MARKER = r"""#include <cstdio>
#include <iostream>
#include <string>
#include <unistd.h>
int main() {
    std::string word;
    std::cin >> word;
    bool seen = access("marker", F_OK) == 0;
    FILE* marker = std::fopen("marker", "w");
    if (marker == nullptr || std::fclose(marker) != 0) {
        return 3;
    }
    std::cout << word << (seen ? " leak" : " clean") << std::endl;
}
"""
# Print the user.leak attribute of their working directory and their source ("-" where unset), then set both to
# their input, which a reset must take away before the next run.
XATTR_PLANTERS = {
    "python": (
        "import os, sys\nseen = []\nfor path in ('.', 'main.py'):\n    try:\n"
        "        seen.append(os.getxattr(path, 'user.leak').decode())\n    except OSError:\n        seen.append('-')\n"
        "    os.setxattr(path, 'user.leak', sys.stdin.read().encode() or b'x')\nprint(' '.join(seen))\n"
    ),
    "cpp": (
        "#include <sys/xattr.h>\n#include <cstdio>\n#include <iostream>\n#include <string>\n"
        "int main() {\n    std::string word;\n    std::cin >> word;\n    char seen[64] = {0};\n"
        '    for (const char* path : {".", "main.cpp"}) {\n'
        '        std::printf("%s ", getxattr(path, "user.leak", seen, 63) > 0 ? seen : "-");\n'
        '        setxattr(path, "user.leak", word.c_str(), word.size(), 0);\n    }\n    std::printf("\\n");\n}\n'
    ),
}
_REPLACE_A_BY_A_FILE = "import shutil\nshutil.rmtree('a')\nopen('a', 'w').close()"
# Prints the input at {path} and keep.txt, then removes keep.txt and whatever is at "a", for a reset to undo.
_READ_THEN_REMOVE = (
    "import os, shutil\nprint(open({path!r}).read(), open('keep.txt').read())\nos.remove('keep.txt')\n"
    "shutil.rmtree('a') if os.path.isdir('a') else os.remove('a')"
)
# Per case: a write_file input; a turn that removes it and puts the other type where it or a directory above it was;
# a later write_file input the turn made room for, which cannot exist beside the earlier one, at the spelling written;
# and the program above for the later input.
REPLACED_INPUTS = {
    "file-over-its-directory": ("a/b", _REPLACE_A_BY_A_FILE, "a", _READ_THEN_REMOVE.format(path="a")),
    "directory-over-a-file": (
        "a",
        "import os\nos.remove('a')\nos.mkdir('a')",
        "a/b",
        _READ_THEN_REMOVE.format(path="a/b"),
    ),
    "file-over-a-deeper-directory": (
        "a/b/c/d",
        "import shutil\nshutil.rmtree('a/b')\nopen('a/b', 'w').close()",
        "a/b",
        _READ_THEN_REMOVE.format(path="a/b"),
    ),
    "directory-over-a-deeper-file": (
        "a/b",
        "import os\nos.remove('a/b')\nos.makedirs('a/b/c')",
        "a/b/c/d",
        _READ_THEN_REMOVE.format(path="a/b/c/d"),
    ),
    "respelled": ("./a//b", _REPLACE_A_BY_A_FILE, "./a/", _READ_THEN_REMOVE.format(path="a")),
}
# Per case: a write_file input; a turn that removes the directory holding it, if there, and the turn's language; and
# a later program, its language and files, whose prepare or build writes a file where that directory was, and what it
# prints.
REMOVED_INPUT_DIRECTORIES = {
    "files-entry": (
        "sol/x",
        "import shutil\nshutil.rmtree('sol', ignore_errors=True)",
        "python",
        "print(open('sol').read())",
        "python",
        {"sol": "S"},
        "S\n",
    ),
    "source": ("main.py/x", "rm -rf main.py", "bash", "print('py ran')", "python", None, "py ran\n"),
    "build-output": (
        "main/x",
        "import shutil\nshutil.rmtree('main', ignore_errors=True)",
        "python",
        '#include <cstdio>\nint main() { std::puts("built"); }\n',
        "cpp",
        None,
        "built\n",
    ),
}
# A turn that puts a directory holding a/c where the write_file input "a" was, and a run that removes "a".
INPUT_MADE_A_DIRECTORY = "import os\nos.remove('a')\nos.mkdir('a')\nopen('a/c', 'w').write('P')"
REMOVES_A = "import os, shutil\nshutil.rmtree('a') if os.path.isdir('a') else os.remove('a')"
# Prints the write_file input "x", then changes it, for a reset to write again.
READS_THEN_CHANGES_X = "print(open('x').read())\nopen('x', 'a').write('+')"
# What every backend refuses a run with when its files entry "sol" lands where a reset wrote the write_file input
# "sol/x" again.
INPUT_COLLISION_REFUSAL = "working directory tampered: session path 'sol' is not a regular file"
# Wording no task message, tool description or tool reply may carry: budgets are enforced, never stated to the model.
RETIRED_BUDGET_PHRASES = (
    "Budgets for this task",
    "runs left",
    "submissions left",
    "limit reached",
    "stated in the task message",
    "You get up to",
    "only graded submission",
    "disabled for this task",
)
# The window around each "submission"/"run" word, where a stated budget would put its count.
_BUDGET_WORD_WINDOW = re.compile(r"[^.\n]{0,24}\b(?:graded\s+)?(?:submissions?|runs?)\b[^.\n]{0,24}", re.IGNORECASE)


class StubSandbox(SandboxExecutor):
    """Always returns the same canned result; by default a clean run printing ``X``."""

    # It runs nothing, so nothing escapes it.
    isolated = True

    def __init__(self, result: SandboxResult | None = None):
        self._result = result or SandboxResult(stdout="X\n", returncode=0)

    def open_session(self):  # pragma: no cover
        raise NotImplementedError

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        return self._result


class SandboxPost(NamedTuple):
    url: str
    payload: dict[str, Any]
    timeout: float | None


class RecordingSandboxSession:
    """A ``requests`` session standing in for SandboxFusion: records every POST and answers one canned body, or raises
    ``exc``."""

    def __init__(self, body: dict[str, Any] | None = None, *, exc: Exception | None = None):
        self.body = FINISHED_RUN if body is None else body
        self.exc = exc
        self.posts: list[SandboxPost] = []

    def post(self, url: str, json: dict[str, Any] | None = None, timeout: float | None = None):
        self.posts.append(SandboxPost(url, json, timeout))
        if self.exc is not None:
            raise self.exc
        return self

    def raise_for_status(self) -> None:
        """The canned answer is always a 200."""

    def json(self) -> dict[str, Any]:
        return self.body


def user_xattr_dir(needs_exec: bool) -> str | None:
    """A fresh scratch directory every user can search, on a filesystem that takes user extended attributes and,
    where ``needs_exec``, runs programs: tmpfs at /dev/shm, the temp dir or the checkout, the first that does; None
    where none does. The caller removes it."""
    for root in ("/dev/shm", tempfile.gettempdir(), str(REPO_ROOT)):
        if not os.path.isdir(root) or (needs_exec and os.statvfs(root).f_flag & os.ST_NOEXEC):
            continue
        path = tempfile.mkdtemp(prefix=SCRATCH_DIR_TAG, dir=root)
        try:
            os.setxattr(path, "user.probe", b"1")
        except OSError:
            shutil.rmtree(path)
            continue
        os.removexattr(path, "user.probe")
        os.chmod(path, 0o755)
        return path
    return None


def retired_budget_phrases(text: str) -> list[str]:
    return [phrase for phrase in RETIRED_BUDGET_PHRASES if phrase in text]


def counts_beside_budget_words(text: str) -> list[str]:
    """Windows of ``text`` with a count beside "submission" or "run"; not for a task message, whose time-limit note is
    one."""
    return [window.group(0) for window in _BUDGET_WORD_WINDOW.finditer(text) if re.search(r"\d", window.group(0))]


def reset_episode(env: Any, context: dict[str, Any]) -> Trajectory:
    ids, _ = env.reset(["solve it"], [context])
    return env.get_trajectories(ids)[0]


def call_tool(env: Any, trajectory: Trajectory, name: str, code: str = "print('X')") -> str:
    """Dispatch one ``name`` tool call through the protocol; returns the observation text."""
    results, _ = env._execute_tool_calls([NativeToolCall(id="c", name=name, arguments={"code": code})], trajectory)
    return results[0].content
