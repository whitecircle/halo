"""Daytona Sandboxes backend (https://www.daytona.io/docs/en/sandboxes). Each session runs in its own Daytona sandbox,
created from a snapshot on first use and deleted on close, and each call is one run of the program runner in it,
through the sandbox's toolbox API. ``DAYTONA_API_KEY`` authenticates every call."""

import atexit
import contextlib
import logging
import math
import os
import shlex
import threading
import time
import uuid
import weakref
from dataclasses import dataclass

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.inlined_source import PROGRAM_RUNNER_FILES, inlined_source
from halo.environments.sandbox.limits import (
    SANDBOX_DEFAULT_COMPILE_MEMORY_MB,
    SANDBOX_DEFAULT_COMPILE_TIMEOUT,
    SANDBOX_DEFAULT_MEMORY_MB,
    ProgramLimits,
)
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.sandbox.runner_messages import Reply, Request, encode
from halo.environments.sandbox.runner_session import (
    SESSION_UIDS,
    RunnerSession,
    decode_reply,
)

logger = logging.getLogger(__name__)

DAYTONA_API_URL = "https://app.daytona.io/api"
RETRIED_STATUSES = (429, 500, 502, 503, 504)
# A create and a program call are POSTs that are never sent again after a status: a retry could make a second sandbox
# or run the program twice. An upload is a POST too, but it only overwrites a file.
IDEMPOTENT_METHODS = frozenset({"GET", "DELETE"})
# The states a new sandbox passes on its way to ``started``; any other state ends the wait as a failed create.
STARTING_STATES = frozenset({"creating", "pending_build", "building_snapshot", "pulling_snapshot", "starting"})
CREATE_POLL_SECONDS = 0.5

# Files of the toolbox's user in the sandbox's /tmp, all in place before any program runs: a program, which runs as
# another user, can read but not replace them.
RUNNER_PATH = "/tmp/halo_program_runner.py"
REQUEST_PATH = "/tmp/halo_runner_request.json"
STDERR_PATH = "/tmp/halo_runner_stderr.txt"
SESSION_DIR = "/halo/session"
# At interpreter exit a delete is sent once and waits this long, so an unreachable API does not hold the process.
EXIT_DELETE_TIMEOUT = 5.0


live_executors: "weakref.WeakSet[DaytonaSandbox]" = weakref.WeakSet()


@atexit.register
def close_live_executors() -> None:
    for executor in list(live_executors):
        # A forked child inherits the registry, but the sandboxes in it are its parent's, which still uses them.
        if executor.pid == os.getpid():
            executor.close(at_exit=True)


class SandboxGone(SandboxInfraError):
    """The sandbox no longer exists: its auto-stop, which deletes it, or a delete removed it."""


@dataclass(frozen=True)
class Sandbox:
    id: str
    toolbox_url: str


def runner_command(interpreter: str) -> str:
    """The runner as root, through passwordless sudo where the toolbox runs as another user, with the toolbox's
    ``PATH``, which sudo's ``secure_path`` would replace. On failure the command prints the end of the runner's stderr
    in place of a reply and exits with the runner's code."""
    runner = f"{shlex.quote(interpreter)} -I {RUNNER_PATH} {REQUEST_PATH} 2>{STDERR_PATH}"
    script = (
        f'if [ "$(id -u)" -eq 0 ]; then {runner}; else sudo -n env PATH="$PATH" {runner}; fi; '
        f'status=$?; [ "$status" -eq 0 ] || tail -n 3 {STDERR_PATH}; exit "$status"'
    )
    # The toolbox runs a command through the first of zsh, bash and sh it finds; sh keeps the script's meaning fixed.
    return f"sh -c {shlex.quote(script)}"


def json_object(response: requests.Response, *fields: str) -> dict:
    """The JSON object a 2xx answer carries, with each of ``fields`` present. Any other body is the service's
    failure."""
    try:
        body = response.json()
    except ValueError as error:
        raise SandboxInfraError("daytona sandbox answered with a body that is not JSON") from error
    if not isinstance(body, dict):
        raise SandboxInfraError("daytona sandbox answered with a body that is not a JSON object")
    missing = [field for field in fields if body.get(field) is None]
    if missing:
        raise SandboxInfraError(f"daytona sandbox answered without {', '.join(missing)}")
    return body


class DaytonaApi:
    """HTTP to Daytona's API and to a sandbox's toolbox. Every failure raises :class:`SandboxInfraError`.

    Connection errors are retried with exponential backoff, and so are 429 and 5xx on GET, DELETE and an upload. A
    create or a program call is sent again only when the connection was never made."""

    def __init__(
        self,
        *,
        api_key_env: str,
        api_url: str,
        request_timeout: float,
        max_retries: int,
        backoff_factor: float,
        session: requests.Session | None,
    ):
        self.api_key_env = api_key_env
        self.api_url = api_url.rstrip("/")
        self.request_timeout = request_timeout
        self.http = self._mounted(session or requests.Session(), max_retries, backoff_factor, IDEMPOTENT_METHODS)
        self.http_uploads = self._mounted(requests.Session(), max_retries, backoff_factor, None)
        self.http_once = requests.Session()

    @staticmethod
    def _mounted(
        http: requests.Session, max_retries: int, backoff_factor: float, methods: frozenset[str] | None
    ) -> requests.Session:
        retry = Retry(
            total=max_retries,
            read=False,
            backoff_factor=backoff_factor,
            status_forcelist=RETRIED_STATUSES,
            allowed_methods=methods,
            raise_on_status=False,
        )
        for scheme in ("https://", "http://"):
            http.mount(scheme, HTTPAdapter(max_retries=retry))
        return http

    def create_sandbox(self, body: dict, *, timeout: float) -> Sandbox:
        """Create a sandbox from ``body`` and wait, ``timeout`` in all, until it is started. A sandbox the call may
        have made is deleted when the create fails or is interrupted."""
        # The name lets a failed create be undone without the service's answer.
        name = f"halo-{uuid.uuid4().hex[:16]}"
        deadline = time.monotonic() + timeout
        try:
            record = json_object(
                self._send("POST", f"{self.api_url}/sandbox", json={"name": name, **body}, timeout=timeout),
                "id",
                "state",
            )
            while record["state"] != "started":
                if record["state"] not in STARTING_STATES:
                    reason = record.get("errorReason") or "no reason given"
                    raise SandboxInfraError(f"daytona sandbox {name!r} is {record['state']}: {reason}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SandboxInfraError(
                        f"daytona sandbox {name!r} was not started within {timeout:g} s (state {record['state']})"
                    )
                time.sleep(min(CREATE_POLL_SECONDS, remaining))
                url = f"{self.api_url}/sandbox/{record['id']}"
                timeout_left = max(deadline - time.monotonic(), 0.1)
                record = json_object(
                    self._send("GET", url, timeout=min(self.request_timeout, timeout_left)), "id", "state"
                )
            if not record.get("toolboxProxyUrl") or not isinstance(record["toolboxProxyUrl"], str):
                raise SandboxInfraError("daytona sandbox answered without toolboxProxyUrl")
            if body.get("networkBlockAll") and record.get("networkBlockAll") is False:
                raise SandboxInfraError(
                    f"daytona sandbox {name!r} started with its network open although networkBlockAll was requested, "
                    f"so it would not confine model-written code. Check the organization's network settings, or pass "
                    f"network_block_all=False to run unconfined under the coding environments' warning."
                )
        except BaseException:
            # The service may hold the sandbox although the create failed here, and it would count against the
            # organization's quota until its auto-stop. One request: a create refused under load is not followed by
            # retried deletes.
            with contextlib.suppress(SandboxInfraError):
                self.delete_sandbox(name, once=True)
            raise
        return Sandbox(id=record["id"], toolbox_url=f"{record['toolboxProxyUrl'].rstrip('/')}/{record['id']}")

    def delete_sandbox(self, sandbox_id: str, *, at_exit: bool = False, once: bool = False) -> None:
        """``once`` sends the delete a single time; ``at_exit`` also bounds its wait."""
        url = f"{self.api_url}/sandbox/{sandbox_id}"
        with contextlib.suppress(SandboxGone):
            if at_exit:
                self._send("DELETE", url, timeout=EXIT_DELETE_TIMEOUT, http=self.http_once)
            elif once:
                self._send("DELETE", url, http=self.http_once)
            else:
                self._send("DELETE", url)

    def upload(self, sandbox: Sandbox, path: str, content: str) -> None:
        self._send(
            "POST",
            f"{sandbox.toolbox_url}/files/upload-v2",
            params={"path": path},
            files={"file": (os.path.basename(path), content.encode("utf-8"))},
            http=self.http_uploads,
        )

    def execute(self, sandbox: Sandbox, command: str, *, deadline: float, timeout: float) -> dict:
        body = {"command": command, "cwd": "/", "timeout": math.ceil(deadline)}
        return json_object(
            self._send("POST", f"{sandbox.toolbox_url}/process/execute", json=body, timeout=timeout), "result"
        )

    def _send(
        self, method: str, url: str, *, timeout: float | None = None, http: requests.Session | None = None, **kwargs
    ) -> requests.Response:
        # The key is read for each call and never stored or logged.
        headers = {"Authorization": f"Bearer {os.environ.get(self.api_key_env, '')}"}
        try:
            response = (http or self.http).request(
                method, url, headers=headers, timeout=timeout or self.request_timeout, **kwargs
            )
            if response.status_code == 404:
                raise SandboxGone(f"daytona sandbox: HTTP 404 from {method} {url}: {response.text[:200]}")
            response.raise_for_status()
            return response
        except requests.Timeout as error:
            raise SandboxInfraError("daytona sandbox request timed out") from error
        except requests.HTTPError as error:
            detail = error.response.text[:200]
            raise SandboxInfraError(f"daytona sandbox: HTTP {error.response.status_code}: {detail}") from error
        except requests.exceptions.InvalidHeader:
            # Its message quotes the header value, which holds the key.
            raise SandboxInfraError(
                f"daytona sandbox: {self.api_key_env} holds a line break, which no HTTP header takes; export it "
                f"without one"
            ) from None
        except requests.RequestException as error:
            raise SandboxInfraError(f"daytona sandbox error: {error}") from error


class DaytonaSandbox(SandboxExecutor):
    """``max_concurrency`` caps the sandboxes this process holds at once. A session holds one until it is closed, and
    a session past the cap waits."""

    def __init__(
        self,
        *,
        api_key_env: str = "DAYTONA_API_KEY",
        api_url: str | None = None,
        target: str | None = None,
        snapshot: str = "daytona-medium",
        network_block_all: bool = True,
        auto_stop_minutes: int = 10,
        interpreter: str = "python3",
        request_timeout: float = 60.0,
        request_overhead: float = 30.0,
        create_timeout: float = 600.0,
        max_retries: int = 4,
        backoff_factor: float = 1.0,
        max_concurrency: int = 10,
        slot_timeout: float = 600.0,
        memory_limit_mb: int = SANDBOX_DEFAULT_MEMORY_MB,
        compile_timeout: float = SANDBOX_DEFAULT_COMPILE_TIMEOUT,
        compile_memory_limit_mb: int = SANDBOX_DEFAULT_COMPILE_MEMORY_MB,
        session: requests.Session | None = None,
    ):
        key = os.environ.get(api_key_env, "")
        if not key:
            raise ValueError(f"the daytona sandbox backend needs the {api_key_env} environment variable")
        if "\r" in key or "\n" in key:
            # requests would refuse the header with a message quoting it, the key included.
            raise ValueError(f"{api_key_env} holds a line break, which no HTTP header takes: export it without one")
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency={max_concurrency} must be at least 1")
        if auto_stop_minutes < 1:
            # 0 turns auto-stop off, and a sandbox a killed trainer left would then run until deleted by hand.
            raise ValueError(f"auto_stop_minutes={auto_stop_minutes} must be at least 1")
        self.api = DaytonaApi(
            api_key_env=api_key_env,
            api_url=api_url or os.environ.get("DAYTONA_API_URL") or DAYTONA_API_URL,
            request_timeout=request_timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            session=session,
        )
        self.api_url = self.api.api_url
        target = target or os.environ.get("DAYTONA_TARGET")
        # A stopped sandbox is deleted at once, so auto-stop also reclaims one a killed trainer left.
        self.create_body = {
            "snapshot": snapshot,
            "labels": {"app": "halo"},
            "networkBlockAll": network_block_all,
            "autoStopInterval": auto_stop_minutes,
            "autoDeleteInterval": 0,
            **({"target": target} if target else {}),
        }
        # With its network blocked a program reaches neither the internet nor the trainer's host.
        self.isolated = network_block_all
        self.interpreter = interpreter
        self.request_overhead = request_overhead
        self.create_timeout = create_timeout
        self.limits = ProgramLimits(
            memory_limit_mb=memory_limit_mb,
            compile_timeout=compile_timeout,
            compile_memory_limit_mb=compile_memory_limit_mb,
        )
        self.max_concurrency = max_concurrency
        self.slot_timeout = slot_timeout
        self.slots = threading.BoundedSemaphore(max_concurrency)
        self._live_sandboxes: set[Sandbox] = set()
        self._lock = threading.Lock()
        self.pid = os.getpid()
        live_executors.add(self)

    def close(self, *, at_exit: bool = False) -> None:
        """Delete every sandbox this executor still holds. Idempotent; never raises."""
        with self._lock:
            sandboxes, self._live_sandboxes = self._live_sandboxes, set()
        for sandbox in sandboxes:
            self.delete_sandbox(sandbox, at_exit=at_exit)
        live_executors.discard(self)

    def take_slot(self) -> None:
        if not self.slots.acquire(timeout=self.slot_timeout):
            raise SandboxInfraError(
                f"no daytona sandbox became free in {self.slot_timeout:g} s: max_concurrency={self.max_concurrency} "
                f"sessions hold one each. Close sessions that are done, or raise max_concurrency within the "
                f"organization's quota."
            )

    def open_session(self) -> "DaytonaSession":
        return DaytonaSession(self)

    def create_sandbox(self) -> Sandbox:
        """A new started sandbox with the runner uploaded."""
        sandbox = self.api.create_sandbox(self.create_body, timeout=self.create_timeout)
        try:
            self.api.upload(sandbox, RUNNER_PATH, inlined_source(PROGRAM_RUNNER_FILES))
        except BaseException:
            self.delete_sandbox(sandbox)
            raise
        with self._lock:
            self._live_sandboxes.add(sandbox)
        return sandbox

    def forget_sandbox(self, sandbox: Sandbox) -> None:
        """Daytona no longer has ``sandbox``, so closing has nothing to delete."""
        with self._lock:
            self._live_sandboxes.discard(sandbox)

    def delete_sandbox(self, sandbox: Sandbox, *, at_exit: bool = False) -> None:
        """Never raises: a sandbox that could not be deleted is removed by its auto-stop."""
        self.forget_sandbox(sandbox)
        try:
            self.api.delete_sandbox(sandbox.id, at_exit=at_exit)
        except SandboxInfraError as error:
            # Billed until its auto-stop; a key without the delete permission fails every delete.
            logger.warning(
                "daytona sandbox %s was not deleted and runs until its auto-stop (%d min): %s",
                sandbox.id,
                self.create_body["autoStopInterval"],
                error,
            )


class DaytonaSession(RunnerSession):
    """One sandbox, created on first use. If Daytona removed it, the next call creates another: a session that only
    ran programs continues with an empty directory, and one that had written files raises from then on."""

    def __init__(self, executor: DaytonaSandbox):
        # A sandbox holds one session, so every session can use the same user.
        super().__init__(SESSION_DIR, uid=SESSION_UIDS[0], limits=executor.limits, interpreter=executor.interpreter)
        self.executor = executor
        self._sandbox: Sandbox | None = None
        self._holds_slot = False

    def exchange(self, request: Request, *, deadline: float) -> Reply:
        api = self.executor.api
        sandbox = self._current_sandbox()
        try:
            api.upload(sandbox, REQUEST_PATH, encode(request))
            answer = api.execute(
                sandbox,
                runner_command(self.interpreter),
                deadline=deadline,
                timeout=deadline + self.executor.request_overhead,
            )
            if answer.get("exitCode") != 0:
                lines = str(answer["result"]).strip().splitlines()
                raise SandboxInfraError(
                    f"daytona sandbox runner exited {answer.get('exitCode')}: {lines[-1] if lines else 'no stderr'}"
                )
            return decode_reply(answer["result"])
        except SandboxGone:
            self.executor.forget_sandbox(sandbox)
            self._sandbox = None
            self.directory_lost()
            raise
        except SandboxInfraError:
            # The sandbox may still hold the program: the next call gets a new one.
            self.executor.delete_sandbox(sandbox)
            self._sandbox = None
            self.directory_lost()
            raise

    def read_file(self, path: str) -> str | None:
        self.reject_unsafe_path(path)
        self.raise_if_files_lost()
        if self._sandbox is None:
            return None
        return super().read_file(path)

    def list_files(self) -> list[str]:
        self.raise_if_files_lost()
        if self._sandbox is None:
            return []
        return super().list_files()

    def close(self) -> None:
        """Delete the sandbox and free its slot. Idempotent; never raises."""
        if self._sandbox is not None:
            self.executor.delete_sandbox(self._sandbox)
            self._sandbox = None
        if self._holds_slot:
            self._holds_slot = False
            self.executor.slots.release()

    def _current_sandbox(self) -> Sandbox:
        if self._sandbox is not None:
            return self._sandbox
        if not self._holds_slot:
            self.executor.take_slot()
            self._holds_slot = True
        try:
            self._sandbox = self.executor.create_sandbox()
        except BaseException:
            self._holds_slot = False
            self.executor.slots.release()
            raise
        return self._sandbox
