"""Local fakes of the hosted sandbox services' HTTP APIs. Each fake sandbox runs the real in-sandbox runner under its
own root directory, so a session's behavior goes through the production runner."""

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

from halo.environments.sandbox import baseten, daytona
from halo.environments.sandbox.runner_messages import Request, RunProgram, decode
from tests.common.session_users import worker_session_uids

API_KEY = "sandbox-secret-key-0123456789"
BASETEN_TOKEN = "sbx-token-1"
UNKNOWN_BASETEN_IMAGE = "sandbox/never-pushed:latest"


class FakeSandboxService:
    """One local HTTP server standing in for a hosted sandbox service, and what the service was asked. ``faults`` maps a
    ``METHOD path`` prefix to statuses returned once each before the real handler runs, ``bodies`` a path prefix to
    bodies that each replace one 2xx answer, ``delay`` a path prefix to seconds held; ``runner_requests`` are the
    requests the backend handed the runner."""

    API_PATH: str

    def __init__(self, handler: type[BaseHTTPRequestHandler]):
        self.requests: list[dict] = []
        self.faults: dict[str, list[int]] = {}
        self.bodies: dict[str, list[bytes]] = {}
        self.delay: dict[str, float] = {}
        self.roots: dict[str, str] = {}
        self.deleted: list[str] = []
        self.named: dict[str, str] = {}
        self.fail_after_create: list[int] = []
        self.runner_requests: list[Request] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        self.api_url = f"http://127.0.0.1:{self.port}{self.API_PATH}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def calls(self, path_prefix: str, method: str | None = None) -> list[dict]:
        return [
            r for r in self.requests if r["path"].startswith(path_prefix) and (method is None or r["method"] == method)
        ]

    def program_runs(self) -> list[RunProgram]:
        return [r.operation for r in self.runner_requests if isinstance(r.operation, RunProgram)]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        for root in self.roots.values():
            shutil.rmtree(root, ignore_errors=True)


class FakeBaseten(FakeSandboxService):
    """Management API under /v1; sandbox ``sbx-N``'s runtime API under /sbx-N, its ``/tmp`` and session directory
    mapped into a private host directory."""

    API_PATH = "/v1"

    def __init__(self):
        fake = self
        self.delay_after_create = 0.0
        self.create_status = "DEPLOYED"
        self.process_status: str | None = None

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status, payload=None, raw=None, ctype="application/json"):
                data = raw if raw is not None else json.dumps(payload or {}).encode()
                for prefix, bodies in fake.bodies.items():
                    if status < 300 and self.path.startswith(prefix) and bodies:
                        data = bodies.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                with contextlib.suppress(BrokenPipeError):
                    self.wfile.write(data)

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                fake.requests.append(
                    {
                        "method": self.command,
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": body,
                    }
                )
                for prefix, statuses in fake.faults.items():
                    if f"{self.command} {self.path}".startswith(prefix) and statuses:
                        return self._reply(statuses.pop(0), {"error": "injected"})
                for prefix, seconds in fake.delay.items():
                    if self.path.startswith(prefix):
                        time.sleep(seconds)
                if self.path == "/v1/token":
                    if self.headers.get("Authorization") != f"Bearer {API_KEY}":
                        return self._reply(401, {"error": "bad key"})
                    return self._reply(200, {"token": BASETEN_TOKEN, "expires_at": "2099-01-01T00:00:00Z"})
                if self.headers.get("Authorization") != f"Bearer {BASETEN_TOKEN}":
                    return self._reply(401, {"error": "bad token"})
                if self.path == "/v1/sandboxes/instances":
                    if body["image"] == UNKNOWN_BASETEN_IMAGE:
                        message = f"Image '{UNKNOWN_BASETEN_IMAGE}' not found. Create and deploy a template sandbox."
                        return self._reply(404, {"code": "NOT_FOUND", "message": message})
                    name = fake.named.get(body["name"]) if body.get("create_if_not_exists") else None
                    if name is not None:
                        url = f"http://127.0.0.1:{fake.port}/{name}/"
                        return self._reply(201, {"name": name, "url": url, "status": "DEPLOYED"})
                    name = f"sbx-{len(fake.roots) + 1}"
                    fake.named[body["name"]] = name
                    # Under /tmp and traversable: the session's user must reach its directory.
                    fake.roots[name] = tempfile.mkdtemp(prefix=f"fake-{name}-", dir="/tmp")
                    os.chmod(fake.roots[name], 0o755)
                    os.makedirs(fake.roots[name] + "/tmp")
                    url = f"http://127.0.0.1:{fake.port}/{name}/"
                    time.sleep(fake.delay_after_create)
                    if fake.fail_after_create:
                        return self._reply(fake.fail_after_create.pop(0), {"error": "injected"})
                    return self._reply(201, {"name": name, "url": url, "status": fake.create_status})
                if self.path.startswith("/v1/sandboxes/instances/") and self.command == "DELETE":
                    requested = self.path.rsplit("/", 1)[-1]
                    name = fake.named.get(requested, requested)
                    if name not in fake.roots:
                        return self._reply(404, {"error": "no sandbox"})
                    fake.deleted.append(name)
                    return self._reply(202, {"status": "DELETING"})
                name, _, rest = self.path.lstrip("/").partition("/")
                root = fake.roots.get(name)
                if root is None or name in fake.deleted:
                    message = f"Resource '{name}' is currently not available."
                    return self._reply(404, {"error": {"code": "WORKLOAD_UNAVAILABLE", "message": message}})

                def mapped(text: str) -> str:
                    return text.replace("/tmp/halo_", root + "/tmp/halo_").replace(
                        baseten.SESSION_DIR, root + baseten.SESSION_DIR
                    )

                if rest.startswith("filesystem/"):
                    path = mapped(unquote(rest[len("filesystem/") :]))
                    if self.command == "PUT":
                        if not os.path.isdir(os.path.dirname(path)):
                            return self._reply(422, {"error": "parent missing"})
                        if path.endswith(baseten.REQUEST_PATH):
                            fake.runner_requests.append(decode(body["content"]))
                        with open(path, "w") as fh:
                            fh.write(mapped(body["content"]))
                        return self._reply(200, {"message": "File created/updated successfully"})
                    if not os.path.isfile(path):
                        return self._reply(404, {"error": "not found"})
                    with open(path, "rb") as fh:
                        return self._reply(200, raw=fh.read(), ctype="application/octet-stream")
                if rest == "process":
                    if fake.process_status is not None:
                        out = {"status": fake.process_status, "exitCode": -1, "stdout": "", "stderr": ""}
                        return self._reply(200, out)
                    try:
                        proc = subprocess.run(
                            mapped(body["command"]), shell=True, cwd=body["workingDir"], capture_output=True,
                            text=True, timeout=body["timeout"],
                        )  # fmt: skip
                        out = {"status": "completed", "exitCode": proc.returncode}
                        out |= {"stdout": proc.stdout, "stderr": proc.stderr}
                    except subprocess.TimeoutExpired:
                        out = {"status": "killed", "exitCode": -1, "stdout": "", "stderr": ""}
                    return self._reply(200, out)
                return self._reply(404, {"error": "no route"})

            do_GET = do_POST = do_PUT = do_DELETE = _handle

            def log_message(self, *args):
                pass

        super().__init__(Handler)


def _multipart_file(content_type: str, body: bytes) -> bytes:
    message = BytesParser(policy=policy.default).parsebytes(f"Content-Type: {content_type}\r\n\r\n".encode() + body)
    (part,) = [part for part in message.iter_parts() if part.get_param("name", header="content-disposition") == "file"]
    return part.get_payload(decode=True)


class FakeDaytona(FakeSandboxService):
    """The API under /api; sandbox ``sbx-N``'s toolbox under /toolbox/sbx-N, its ``/tmp`` and session directory mapped
    into a private host directory. ``fail_after_create`` statuses each answer one create the
    fake carried out; ``polls_to_start`` is how many answers a new sandbox gives
    ``creating`` before ``started``, or ``failed_state`` when set; ``bin_dir`` goes first on the PATH of each executed
    command."""

    API_PATH = "/api"

    def __init__(self):
        fake = self
        self.polls_left: dict[str, int] = {}
        self.polls_to_start = 0
        self.failed_state: str | None = None
        self.toolbox_proxy_url: str | None = None
        self.bin_dir: str | None = None

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status, payload=None):
                data = json.dumps(payload or {}).encode()
                for prefix, bodies in fake.bodies.items():
                    if status < 300 and self.path.startswith(prefix) and bodies:
                        data = bodies.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if status == 429:
                    self.send_header("Retry-After", "0")
                self.end_headers()
                with contextlib.suppress(BrokenPipeError):
                    self.wfile.write(data)

            def _record(self, path):
                return {
                    "id": path,
                    "name": next(name for name, sid in fake.named.items() if sid == path),
                    "state": "creating" if fake.polls_left[path] > 0 else fake.failed_state or "started",
                    "errorReason": "injected" if fake.failed_state else None,
                    "toolboxProxyUrl": (
                        f"http://127.0.0.1:{fake.port}/toolbox"
                        if fake.toolbox_proxy_url is None
                        else fake.toolbox_proxy_url
                    ),
                }

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                url = urlsplit(self.path)
                ctype = self.headers.get("Content-Type") or ""
                body = json.loads(raw) if raw and ctype.startswith("application/json") else None
                fake.requests.append(
                    {"method": self.command, "path": url.path, "auth": self.headers.get("Authorization"), "body": body}
                )
                for prefix, statuses in fake.faults.items():
                    if f"{self.command} {url.path}".startswith(prefix) and statuses:
                        return self._reply(statuses.pop(0), {"message": "injected"})
                for prefix, seconds in list(fake.delay.items()):
                    if url.path.startswith(prefix):
                        time.sleep(seconds)
                if self.headers.get("Authorization") != f"Bearer {API_KEY}":
                    return self._reply(401, {"message": "bad key"})
                if url.path == "/api/sandbox" and self.command == "POST":
                    sid = f"sbx-{len(fake.roots) + 1}"
                    fake.named[body["name"]] = sid
                    # Under /tmp and traversable: the session's user must reach its directory.
                    fake.roots[sid] = tempfile.mkdtemp(prefix=f"fake-{sid}-", dir="/tmp")
                    os.chmod(fake.roots[sid], 0o755)
                    os.makedirs(fake.roots[sid] + "/tmp")
                    fake.polls_left[sid] = fake.polls_to_start
                    if fake.fail_after_create:
                        return self._reply(fake.fail_after_create.pop(0), {"message": "injected"})
                    return self._reply(200, self._record(sid))
                if url.path.startswith("/api/sandbox/"):
                    requested = url.path.rsplit("/", 1)[-1]
                    sid = fake.named.get(requested, requested)
                    if sid not in fake.roots or sid in fake.deleted:
                        return self._reply(404, {"message": f"Sandbox {requested} not found"})
                    if self.command == "DELETE":
                        fake.deleted.append(sid)
                        return self._reply(200)
                    fake.polls_left[sid] -= 1
                    return self._reply(200, self._record(sid))
                _, _, sid, rest = url.path.split("/", 3)
                root = fake.roots.get(sid)
                if root is None or sid in fake.deleted:
                    return self._reply(404, {"message": f"Sandbox {sid} not found"})

                def mapped(text: str) -> str:
                    return text.replace("/tmp/halo_", root + "/tmp/halo_").replace(
                        daytona.SESSION_DIR, root + daytona.SESSION_DIR
                    )

                if rest == "files/upload-v2":
                    (path,) = parse_qs(url.query)["path"]
                    content = _multipart_file(ctype, raw).decode()
                    if path == daytona.REQUEST_PATH:
                        fake.runner_requests.append(decode(content))
                    with open(mapped(path), "w") as fh:
                        fh.write(mapped(content))
                    return self._reply(200, {"path": path})
                if rest == "process/execute":
                    env = dict(os.environ)
                    if fake.bin_dir is not None:
                        env["PATH"] = f"{fake.bin_dir}:{env['PATH']}"
                    try:
                        proc = subprocess.run(
                            mapped(body["command"]), shell=True, cwd=body["cwd"], capture_output=True, text=True,
                            timeout=body["timeout"], env=env,
                        )  # fmt: skip
                    except subprocess.TimeoutExpired:
                        return self._reply(408, {"message": "command timed out"})
                    return self._reply(200, {"exitCode": proc.returncode, "result": proc.stdout})
                return self._reply(404, {"message": "no route"})

            do_GET = do_POST = do_DELETE = _handle

            def log_message(self, *args):
                pass

        super().__init__(Handler)

    def close(self) -> None:
        super().close()
        if self.bin_dir is not None:
            shutil.rmtree(self.bin_dir, ignore_errors=True)


@dataclass(frozen=True)
class SandboxService:
    """One hosted backend and its fake. ``sandbox_path`` prefixes a sandbox's management route, ``process_path`` is the
    route that starts a program in the first sandbox, ``runner_upload`` the ``faults`` key of its runner's upload."""

    backend: str
    module: ModuleType
    executor: type
    fake_type: type[FakeSandboxService]
    key_variable: str
    sandbox_path: str
    process_path: str
    runner_upload: str
    fake: FakeSandboxService | None = None

    def sandbox(self, **kwargs):
        return self.executor(api_url=self.fake.api_url, backoff_factor=0, **kwargs)

    @property
    def secrets(self) -> tuple[str, ...]:
        return API_KEY, BASETEN_TOKEN


SERVICES = {
    "baseten": SandboxService(
        "baseten",
        baseten,
        baseten.BasetenSandbox,
        FakeBaseten,
        "BASETEN_API_KEY",
        "/v1/sandboxes/instances/",
        "/sbx-1/process",
        f"PUT /sbx-1/filesystem/%2F{baseten.RUNNER_PATH.lstrip('/')}",
    ),
    "daytona": SandboxService(
        "daytona",
        daytona,
        daytona.DaytonaSandbox,
        FakeDaytona,
        "DAYTONA_API_KEY",
        "/api/sandbox/",
        "/toolbox/sbx-1/process/execute",
        "POST /toolbox/sbx-1/files/upload-v2",
    ),
}


@contextlib.contextmanager
def serve(backend: str, monkeypatch) -> Iterator[SandboxService]:
    if os.geteuid() != 0:
        pytest.skip("the runner sets the session's user, which takes root")
    service = SERVICES[backend]
    monkeypatch.setenv(service.key_variable, API_KEY)
    for name in [name for name in os.environ if name.startswith("HALO_SANDBOX_")] + [
        "DAYTONA_API_URL",
        "DAYTONA_TARGET",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(service.module, "SESSION_UIDS", worker_session_uids())
    monkeypatch.setattr(daytona, "CREATE_POLL_SECONDS", 0.01)
    fake = service.fake_type()
    try:
        yield replace(service, fake=fake)
    finally:
        fake.close()
