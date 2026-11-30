"""Pin the installed package's runtime surface: one dependency, and no third-party HTTP stack at import."""

from __future__ import annotations

import importlib.metadata
import re
import subprocess
import sys


def test_runtime_requirements_are_only_msgspec_yaml() -> None:
    requirements = importlib.metadata.requires("whitehalo") or []
    runtime = [entry for entry in requirements if "extra ==" not in entry]
    names = [re.sub(r"[\s<>=!~,;(].*$", "", entry) for entry in runtime]
    assert names == ["msgspec[yaml]"], runtime


def test_import_loads_no_third_party_http_stack() -> None:
    script = "import sys, whitehalo; print(' '.join(sorted({name.split('.')[0] for name in sys.modules})))"
    loaded = set(
        subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.split()
    )
    assert {"whitehalo", "msgspec"} <= loaded
    assert not loaded & {"urllib3", "niquests", "h11"}
