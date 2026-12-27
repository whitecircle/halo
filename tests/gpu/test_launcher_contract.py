"""Contract tests for the GPU-suite launcher: a misclassified verdict voids the whole tier silently.

Pytest-native and GPU-free, but marked ``gpu``/``core`` because they gate the GPU tier and must run wherever it runs.
"""

import contextlib
import json
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.common.reporting import RESULT_SENTINEL
from tests.gpu import conftest as launcher
from tests.gpu.manifest import TestSpec, script_path

pytestmark = [pytest.mark.gpu, pytest.mark.core]


def _case(monkeypatch, code, stdout, leaked=(), *, nproc=1):
    """A GPUCase whose launch is replaced by a canned ``(exit code, stdout, leaked pids)``."""
    case = launcher.GPUCase("fake/test_x.py", TestSpec(nproc=nproc, markers=("gpu",)), "")
    monkeypatch.setattr(case, "_launch_once", lambda tmp_path: (code, stdout, list(leaked)))
    return case


def _result_line(status: str, checks: dict) -> str:
    return f"{RESULT_SENTINEL} " + json.dumps({"status": status, "checks": checks, "metrics": {}})


def _verdict(case, tmp_path) -> tuple[str, str]:
    try:
        case.run(tmp_path)
    except BaseException as e:
        return "fail", str(getattr(e, "msg", e))
    return "pass", ""


def test_failed_check_is_a_failure(monkeypatch, tmp_path):
    case = _case(monkeypatch, 1, _result_line("fail", {"loss_matches": False}))
    outcome, msg = _verdict(case, tmp_path)
    assert outcome == "fail", "a result line with status=fail was reported as a pass"
    assert "loss_matches" in msg, f"the failing check must be named in the report, got: {msg}"


def test_crash_with_no_result_line_is_an_error(monkeypatch, tmp_path):
    case = _case(monkeypatch, 1, "Traceback ...\nImportError: no module named x\n")
    outcome, msg = _verdict(case, tmp_path)
    assert outcome == "fail", "a non-zero exit with no result line was reported as a pass"
    assert "no result line" in msg, msg


def test_non_zero_rank_failure_is_a_fail_not_an_infra_error(monkeypatch, tmp_path):
    stdout = "[Rank 1] FAILED CHECKS: ['grad_matches']\n" + _result_line("pass", {"grad_matches": True})
    case = _case(monkeypatch, 1, stdout, nproc=2)
    outcome, msg = _verdict(case, tmp_path)
    assert outcome == "fail", "a rank-1-only failure was swallowed"
    assert "non-zero rank failed" in msg, f"must be attributed to a non-zero rank, got: {msg}"
    assert "no result line" not in msg, f"misreported as a missing result line: {msg}"


def test_passing_run_passes(monkeypatch, tmp_path):
    case = _case(monkeypatch, 0, _result_line("pass", {"loss_matches": True}))
    assert _verdict(case, tmp_path)[0] == "pass"


def test_declined_run_is_skipped_through_the_rank_prefix(monkeypatch, tmp_path):
    """``log()`` stamps ``[Rank N] `` and torchrun interleaves mid-line, so the launcher scans for the marker.
    Anchoring at line start makes an unrun test look like a passing one."""
    case = _case(monkeypatch, 0, "[Rank 0] SKIP: local model path missing: org/model\n")
    with pytest.raises(pytest.skip.Exception, match="local model path missing"):
        case.run(tmp_path)


def test_a_silent_exit_zero_is_still_a_pass(monkeypatch, tmp_path):
    """Exit-code-only scripts have no other channel, so a clean exit with neither a result line nor a SKIP stays a
    PASS."""
    assert _verdict(_case(monkeypatch, 0, "done\n"), tmp_path)[0] == "pass"


def _launched(monkeypatch, tmp_path, spec: TestSpec) -> tuple[list[str], dict]:
    seen = {}

    class _Done:
        returncode = 0

        def communicate(self, timeout):
            return "", None

    def popen(cmd, env, **kwargs):
        seen.update(cmd=cmd, env=env)
        return _Done()

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    launcher.GPUCase("fake/test_x.py", spec, "--method sft")._launch_once(tmp_path)
    return seen["cmd"], seen["env"]


def test_a_python_row_runs_its_script_as_one_process_told_how_many_ranks_to_start(monkeypatch, tmp_path):
    """Under torchrun a ``halo launch`` driver would itself be ``nproc`` ranks, each launching ``nproc`` more onto the
    same GPUs."""
    cmd, env = _launched(monkeypatch, tmp_path, TestSpec(nproc=2, markers=("gpu",), launcher="python"))
    assert cmd == [sys.executable, str(script_path("fake/test_x.py")), "--method", "sft"]
    assert env[launcher._NPROC_VAR] == "2"
    assert env[launcher._LAUNCH_ID_VAR], "the driver's own launches inherit the id the timeout sweep keys on"


def test_a_torchrun_row_still_launches_its_ranks_under_torchrun(monkeypatch, tmp_path):
    cmd, env = _launched(monkeypatch, tmp_path, TestSpec(nproc=2, markers=("gpu",)))
    assert cmd[:4] == [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2"]
    assert cmd[-3:] == [str(script_path("fake/test_x.py")), "--method", "sft"]
    assert launcher._NPROC_VAR not in env


def test_timeout_reports_workers_it_could_not_kill(monkeypatch, tmp_path):
    case = _case(monkeypatch, None, "", leaked=[4242, 4243])
    outcome, msg = _verdict(case, tmp_path)
    assert outcome == "fail"
    assert "TIMEOUT" in msg and "4242" in msg, f"leaked workers must be named so the run is distrusted: {msg}"


def test_oom_on_a_small_tier_is_not_skipped(monkeypatch, tmp_path):
    """An OOM at nproc=2 is a real error: that config must fit."""
    case = _case(monkeypatch, 1, "torch.OutOfMemoryError: CUDA out of memory\n", nproc=2)
    outcome, msg = _verdict(case, tmp_path)
    assert outcome == "fail" and "OOM" in msg, msg


def test_kill_launch_sweeps_workers_outside_the_agent_process_group():
    """A ``killpg`` on the agent alone leaves workers in their own sessions holding GPUs and the stdout pipe, which
    stalls the drain and poisons later nodes."""
    launch_id = "halo-launcher-contract-probe"
    env = {launcher._LAUNCH_ID_VAR: launch_id}
    agent = subprocess.Popen(["/bin/sh", "-c", "sleep 300"], env=env, start_new_session=True)
    # Its own session, like a torchrun worker: outside the agent's process group.
    worker = subprocess.Popen(["/bin/sh", "-c", "sleep 300"], env=env, start_new_session=True)
    try:
        # Popen returns once the child is forked, and /proc/<pid>/environ carries the marker only after the exec, so
        # poll and assert on what the poll saw: re-surveying would race the process-table churn.
        deadline = time.monotonic() + 30
        survivors: list[int] = []
        while time.monotonic() < deadline:
            survivors = launcher._launch_survivors(launch_id)
            if agent.pid in survivors and worker.pid in survivors:
                break
            time.sleep(0.05)
        assert worker.pid in survivors, "the marker sweep did not see the worker"
        leaked = launcher._kill_launch(agent, launch_id)
        assert leaked == [], f"processes survived the timeout kill: {leaked}"
        assert worker.wait(timeout=30) is not None, (
            "the worker outside the agent's process group survived the timeout kill"
        )
    finally:
        for p in (agent, worker):
            with contextlib.suppress(ProcessLookupError):
                p.kill()
            p.wait(timeout=10)


def _socket_limit(monkeypatch, root, spare: int) -> None:
    monkeypatch.setattr(launcher, "_AF_UNIX_MAX", len(str(root)) + spare + launcher._SOCKET_SUFFIX_BUDGET)


def test_a_tmp_path_with_room_for_a_socket_is_used_as_is(monkeypatch, tmp_path):
    _socket_limit(monkeypatch, tmp_path.parent, spare=len(tmp_path.name) + 1)
    assert launcher._socket_safe_tmpdir(tmp_path) == tmp_path


def test_a_deep_tmp_path_moves_to_a_short_sibling(monkeypatch, tmp_path):
    deep = tmp_path / ("d" * 40)
    deep.mkdir()
    _socket_limit(monkeypatch, tmp_path, spare=12)  # "/h" + mkdtemp's 8 random characters fit.
    short = launcher._socket_safe_tmpdir(deep)
    assert short.parent == tmp_path
    assert len(str(short)) + launcher._SOCKET_SUFFIX_BUDGET <= launcher._AF_UNIX_MAX


def test_a_basetemp_too_deep_for_any_socket_is_a_usage_error(monkeypatch, tmp_path):
    """Every ``datasets`` map would die on a bare EOFError, so the launcher refuses, names TMPDIR, and leaves no
    sibling."""
    node = tmp_path / "node"
    node.mkdir()
    _socket_limit(monkeypatch, tmp_path, spare=4)
    with pytest.raises(pytest.UsageError, match="TMPDIR"):
        launcher._socket_safe_tmpdir(node)
    assert list(tmp_path.iterdir()) == [node]


def test_zero_visible_gpus_is_an_error_not_a_green_tier(monkeypatch):
    class FakeItem:
        def __init__(self, case):
            self.callspec = type("CallSpec", (), {"params": {"gpu_case": case}})()
            self.markers = []

        def add_marker(self, marker):
            self.markers.append(marker)

    monkeypatch.setattr(launcher, "_gpu_count", lambda: 0)
    monkeypatch.setattr(launcher, "unregistered_scripts", lambda: [])
    monkeypatch.setattr(launcher, "stale_entries", lambda: [])
    items = [FakeItem(launcher.GPUCase("fake/test_x.py", TestSpec(nproc=2, markers=("gpu",)), ""))]
    with pytest.raises(pytest.UsageError, match="no GPU is visible"):
        launcher.pytest_collection_modifyitems(None, items)
    assert items[0].markers == [], "nodes must not be silently skipped when no GPU is visible"


@pytest.mark.parametrize("mixed", [False, True])
def test_port_budget_counts_retries_but_not_skips_or_python_rows(monkeypatch, mixed):
    monkeypatch.setattr(launcher, "_gpu_count", lambda: 2)
    monkeypatch.setattr(launcher, "_server_is_up", lambda url: False)
    monkeypatch.delenv(launcher._REQUIRE_SERVER_VAR, raising=False)
    budget = mock.Mock()
    monkeypatch.setattr(launcher, "_ensure_port_budget", budget)
    specs = [
        TestSpec(2),
        TestSpec(2, flaky=True),
        TestSpec(2, launcher="python"),
        TestSpec(4),
        TestSpec(2, markers=("vllm_server",)),
    ]
    cases = [launcher.GPUCase("fake/test_x.py", spec, "") for spec in specs]
    items = [mock.Mock(callspec=SimpleNamespace(params={"gpu_case": case}), keywords={"gpu"}) for case in cases]
    if mixed:
        items.append(SimpleNamespace(keywords={"cpu"}))
    config = SimpleNamespace(option=SimpleNamespace(collectonly=False))
    launcher.pytest_collection_modifyitems(config, items)
    budget.assert_called_once_with(4, mixed=mixed)


@pytest.fixture
def file_limits(monkeypatch):
    limits = mock.Mock(RLIM_INFINITY=launcher.resource.RLIM_INFINITY)
    monkeypatch.setattr(launcher, "os", SimpleNamespace(listdir=lambda path: range(23)))
    monkeypatch.setattr(launcher, "resource", limits)
    return limits


def test_port_budget_raises_only_the_soft_limit(file_limits):
    file_limits.getrlimit.return_value = (1024, 4096)
    launcher._ensure_port_budget(1800)
    needed = 1800 + 23 + launcher._LAUNCH_FD_MARGIN

    file_limits.getrlimit.return_value = (4096, 4096)
    launcher._ensure_port_budget(1800)
    file_limits.getrlimit.return_value = (1024, 1024)
    with pytest.raises(pytest.UsageError, match="--ulimit nofile="):
        launcher._ensure_port_budget(1800)
    file_limits.setrlimit.assert_called_once_with(file_limits.RLIMIT_NOFILE, (needed, 4096))


@pytest.mark.parametrize(("hard", "expected"), [(4096, 2800), (2048, 2048), (launcher.resource.RLIM_INFINITY, 2800)])
def test_mixed_session_preserves_room_for_cpu_ports(file_limits, hard, expected):
    file_limits.getrlimit.return_value = (1024, hard)
    launcher._ensure_port_budget(1776, mixed=True)
    file_limits.setrlimit.assert_called_once_with(file_limits.RLIMIT_NOFILE, (expected, hard))


def test_server_tier_skips_when_its_engine_is_absent_and_names_how_to_start_it():
    """Failing would bury the tier's signal under nine red herrings; the skip reason carries the command that fixes
    it."""
    launcher._server_is_up.cache_clear()
    with mock.patch.object(launcher, "_server_is_up", return_value=False):
        vllm = launcher._absent_server(("gpu", "full", "vllm_server"))
        sglang = launcher._absent_server(("gpu", "full", "sglang_server"))
    assert vllm and "docker-compose.vllm.yml" in vllm
    assert sglang and "docker-compose.sglang.yml" in sglang


def test_only_server_tier_nodes_are_skipped_and_only_while_the_engine_is_down():
    """An ordinary GPU node has no engine to wait for, and a server node whose engine is up must run."""
    with mock.patch.object(launcher, "_server_is_up", return_value=False):
        assert launcher._absent_server(("gpu", "core", "2gpu", "ep")) is None
    with mock.patch.object(launcher, "_server_is_up", return_value=True):
        assert launcher._absent_server(("gpu", "full", "vllm_server")) is None


def test_scheme_less_server_url_is_probed_not_condemned():
    """``VLLM_SERVER_URL=localhost:8000`` passes the Makefile's ``curl`` gate and urllib raises ``ValueError`` on it;
    read as down, the whole tier would silently skip. The probe normalizes the scheme."""
    seen = []
    with mock.patch.object(
        launcher.urllib.request,
        "urlopen",
        side_effect=lambda url, timeout: seen.append(url) or (_ for _ in ()).throw(OSError()),
    ):
        launcher._server_is_up.cache_clear()
        launcher._server_is_up("localhost:8000")
    assert seen == ["http://localhost:8000/health"]
    launcher._server_is_up.cache_clear()
