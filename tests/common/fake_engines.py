"""HTTP stand-ins for the rollout engines' control planes; each acts on a request before replying, so a scripted
failure keeps its state change."""

import base64
import io
import json
import pathlib
import pickle
import re
import threading
import time
from collections import deque
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import requests
import torch
from safetensors.torch import load_file
from torch.distributed import TCPStore

from halo.weight_sync.clients.base import WeightSyncClientBase
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.repo import REPO_ROOT

# vLLM's default CUDA-graph capture ceiling on H100/H200 (1024 on B200/B300): prefills up to this replay a captured
# graph.
GRAPH_CAPTURE_TOKENS = 512
# Tells a request's retries apart from new requests.
CALL_ID_HEADER = "X-Halo-Call-Id"
# SGLang 0.5.22's own refusals on its weight-update group and session routes.
SGLANG_NO_GROUP = "The group to be destroyed does not exist."
SGLANG_NO_SESSION = "no weight-update session is open; call begin_weight_update() first"
SGLANG_SESSION_OPEN = "a weight-update session is already open; call end_weight_update() first"


def engine_reply(status: int, body: dict) -> requests.Response:
    """A reply of ``status`` carrying ``body`` as JSON, for a test that stands in for the client's request."""
    reply = requests.Response()
    reply.status_code = status
    reply.raw = io.BytesIO(json.dumps(body).encode())
    return reply


def candidate_distribution(k: int, sampled: int) -> tuple[list[int], list[float]]:
    """A one-token reply's top ``k`` of a toy vocabulary (probabilities 1/2, 1/4, ... with ``sampled`` the largest), as
    ids and log-probs, descending."""
    ids = [sampled] + [sampled + 1 + j for j in range(k - 1)]
    return ids, [-(j + 1) * float(np.log(2.0)) for j in range(k)]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.fake.handle(self, "GET", None)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.fake.handle(self, "POST", json.loads(raw) if raw else None)


class FakeEngineServer:
    """One engine's routes on a loopback port, with failures scripted per path. ``status[path]`` answers every request;
    ``replies[path]`` answers the next ones first. ``refuse`` answers 503 before the engine acts, and
    ``refusals[path] = (status, message)`` answers that, worded as the engine words a refusal; ``hold`` keeps the reply
    until :meth:`release`; ``delay_s[path]`` delays each reply."""

    CLIENT_CLASS: type[WeightSyncClientBase]
    # vLLM's raw default, its processed mode (temperature and nucleus renormalization), or SGLang's (temperature only).
    LOGPROBS_MODE: str

    def __init__(self):
        self.paused = False
        # What /server_info reports; each engine spells these its own way.
        self.toolkit_image = True
        self.moe_backend = "triton"
        self.reasoning_parser = ""
        self.tool_call_parser = "family"
        self.dtype = "bfloat16"
        # Empty for a server that runs unquantized.
        self.quantization = ""
        # The prompt ids a chat completion's reply carries.
        self.render_prompt = lambda body: [1, 2, 3]
        self.captures_routing = False
        # Declared on the model card only when set, as a server without one reports no context window.
        self.max_model_len: int | None = None
        self.logprobs_mode = self.LOGPROBS_MODE
        # An engine whose prompt log-probs depend on whether the prefill replayed a graph (the V1 runner's spec-decode
        # overwrite).
        self.graph_prefill_shift = 0.0
        self.graph_capture_tokens = GRAPH_CAPTURE_TOKENS
        self.requests: list[str] = []
        self.receipts: list[str | None] = []
        self.bodies: dict[str, dict] = {}
        self.posted: list[tuple[str, dict]] = []
        self.queries: dict[str, str] = {}
        self.status: dict[str, int] = {}
        self.replies: dict[str, deque[int]] = {}
        self.refuse: set[str] = set()
        self.refusals: dict[str, tuple[int, str]] = {}
        self.hold: set[str] = set()
        self.delay_s: dict[str, float] = {}
        self._released = threading.Event()
        self._lock = threading.Condition()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.fake = self
        self.netloc = f"127.0.0.1:{self._httpd.server_address[1]}"
        self.url = f"http://{self.netloc}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @staticmethod
    def prefill_logprob(token: int, shift: float) -> float:
        return -((token % 7) + 1) / 10 + shift

    def prefill_shift(self, num_tokens: int) -> float:
        return self.graph_prefill_shift if num_tokens <= self.graph_capture_tokens else 0.0

    def handle(self, request: BaseHTTPRequestHandler, method: str, body: dict | None) -> None:
        path, _, query = request.path.partition("?")
        with self._lock:
            self.requests.append(f"{method} {path}")
            self.receipts.append(request.headers.get(CALL_ID_HEADER))
            if method == "POST":
                self.queries[path] = query
                if body is not None:
                    self.bodies[path] = body
                    self.posted.append((path, body))
            if path in self.refuse:
                code, reply = 503, {}
            elif path in self.refusals:
                code, message = self.refusals[path]
                reply = {"success": False, "message": message}
            else:
                code, reply = self.answer(method, path, body) or (404, {})
                scripted = self.replies.get(path)
                code = scripted.popleft() if scripted else self.status.get(path, code)
            self._lock.notify_all()
        if path in self.delay_s:
            time.sleep(self.delay_s[path])
        if path in self.hold:
            self._released.wait()
        is_text = isinstance(reply, str)
        payload = (reply if is_text else json.dumps(reply)).encode()
        request.send_response(code)
        request.send_header("Content-Type", "text/plain" if is_text else "application/json")
        request.send_header("Content-Length", str(len(payload)))
        request.end_headers()
        request.wfile.write(payload)

    def answer(self, method: str, path: str, body: dict | None) -> tuple[int, dict | str] | None:
        """Act on one request and return ``(status, reply)``, or None for a route the engine lacks. Called under the
        server's lock."""
        if (method, path) == ("GET", "/health"):
            return 200, {}
        if (method, path) == ("GET", "/v1/models"):
            card = {"id": "fake-model"}
            if self.max_model_len is not None:
                card["max_model_len"] = self.max_model_len
            return 200, {"data": [card]}
        if (method, path) == ("POST", "/v1/completions"):
            values = self._completion_logprobs(body)
            top = {f"tok{i}": value for i, value in enumerate(values)}
            choice = {"text": "tok0", "logprobs": {"token_logprobs": [values[0]], "top_logprobs": [top]}}
            return 200, {"choices": [choice]}
        return None

    def _completion_logprobs(self, body: dict) -> list[float]:
        logits = torch.tensor([2.0, 0.0, -1.0])
        if self.logprobs_mode == "raw_logprobs":
            return torch.log_softmax(logits, dim=0).tolist()
        logprobs = torch.log_softmax(logits / float(body.get("temperature", 1.0)), dim=0)
        if self.logprobs_mode == "processed_logprobs" and float(body.get("top_p", 1.0)) < 1.0:
            probs = logprobs.exp()
            keep = probs.cumsum(0) - probs < float(body["top_p"])
            logprobs = torch.where(keep, torch.log(probs / probs[keep].sum()), torch.full_like(probs, -1e9))
        return logprobs.tolist()

    def count(self, entry: str) -> int:
        with self._lock:
            return self.requests.count(entry)

    def wait_for_request(self, entry: str, timeout: float = 30.0) -> None:
        """Block until a request ``entry`` (``"<METHOD> <path>"``) arrived, raising after ``timeout`` seconds."""
        with self._lock:
            if not self._lock.wait_for(lambda: entry in self.requests, timeout):
                raise TimeoutError(f"{entry} never reached {self.url}")

    def received(self, call_id: str) -> int:
        """How many requests carrying ``call_id`` arrived: one, plus its retries."""
        with self._lock:
            return self.receipts.count(call_id)

    def release(self) -> None:
        """Answer every held request, and every later one at once."""
        self._released.set()

    def close(self) -> None:
        self.release()
        self._httpd.shutdown()
        self._httpd.server_close()


class FakeVLLMServer(FakeEngineServer):
    """vLLM's weight-transfer routes: tracks pause and layerwise-reload state; workers join the rendezvous store in the
    background on init. Refuses init or update requests whose fields are not the ones ``Dockerfile.vllm``'s release
    declares, as the engine does."""

    CLIENT_CLASS = VLLMWeightSyncClient
    LOGPROBS_MODE = "raw_logprobs"
    VERSION = re.search(r"^ARG VLLM_VERSION=(\S+)$", (REPO_ROOT / "Dockerfile.vllm").read_text(), re.M).group(1)
    INIT_INFO_FIELDS = frozenset(
        {
            "master_address",
            "master_port",
            "rank_offset",
            "world_size",
            "nccl_unique_id_b64",
            "packed",
            "packed_buffer_size_bytes",
            "packed_num_buffers",
        }
    )
    UPDATE_INFO_FIELDS = frozenset({"names", "dtype_names", "shapes"})

    def __init__(self):
        super().__init__()
        self.version = self.VERSION
        # ``--config-format`` as launched; ``auto`` is the engine's default.
        self.config_format = "auto"
        # The image's identity row on /server_info, reported while ``toolkit_image`` is set.
        self.identity = f"{VLLMWeightSyncClient.IMAGE.build}|vllm_layerwise_reload_patch"
        self.update_open = False
        self.world_size = 1
        self.tp_size = 8
        self.pp_size = 1
        self.dp_size = 1
        # The launch id a restart changes; reported only when set, as an engine whose id the client never read.
        self.instance_id: str | None = None
        self.strict_tool_calling = False
        self.returns_token_ids = True
        # Held so the workers' store connections live until close(), as an engine's workers stay joined.
        self.joined_stores: list[TCPStore] = []
        # Set to launch with --enable-lora (its lora_config); the adapters it then holds, name -> directory.
        self.lora: dict | None = None
        self.adapters: dict[str, str] = {}
        # VLLM_ALLOW_RUNTIME_LORA_UPDATING, which registers the adapter routes, as the parsed bool or the string it was
        # set to; None leaves it out of the report.
        self.runtime_lora_updating: bool | str | None = True
        # The launch's --model and --revision, as /server_info reports them.
        self.model_path = "/models/policy"
        self.revision: str | None = None
        # The ``model`` each prefill score request named.
        self.score_models: list[str] = []
        # Set to launch with a speculative config: each engine's running (accepted, drafted) tokens.
        self.draft_counts: list[tuple[int, int]] | None = None

    def restart(self) -> None:
        """A process restart: the adapter registry is gone."""
        self.adapters.clear()
        self.paused = False
        self.update_open = False

    def _metrics_text(self) -> str:
        """The sample lines a scrape of the engine carries, a counter's creation time among them."""
        lines = ['vllm:generation_tokens_total{engine="0",model_name="m"} 900.0']
        for engine, (accepted, drafted) in enumerate(self.draft_counts or []):
            labels = f'engine="{engine}",model_name="m"'
            lines += [
                f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} {float(drafted)}",
                f"vllm:spec_decode_num_draft_tokens_created{{{labels}}} 1.7e+09",
                f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {float(accepted)}",
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="0"}} 5.0',
            ]
        return "\n".join(lines) + "\n"

    def answer(self, method: str, path: str, body: dict | None) -> tuple[int, dict | str] | None:
        if (method, path) == ("GET", "/metrics"):
            return 200, self._metrics_text()
        if (method, path) == ("GET", "/is_paused"):
            return 200, {"is_paused": self.paused}
        if (method, path) == ("GET", "/get_world_size"):
            return 200, {"world_size": self.world_size}
        if (method, path) == ("GET", "/server_info"):
            env = {"VLLM_ENFORCE_STRICT_TOOL_CALLING": self.strict_tool_calling}
            if self.toolkit_image:
                env["VLLM_HALO_PATCHES"] = self.identity
            if self.runtime_lora_updating is not None:
                env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = self.runtime_lora_updating
            config = {
                **({} if self.instance_id is None else {"instance_id": self.instance_id}),
                "kernel_config": {"moe_backend": self.moe_backend},
                "structured_outputs_config": {"reasoning_parser": self.reasoning_parser},
                "aux_output_config": {"enable_return_routed_experts": self.captures_routing},
                "model_config": {
                    "dtype": self.dtype,
                    "quantization": self.quantization or None,
                    "model": self.model_path,
                    "revision": self.revision,
                    "config_format": self.config_format,
                    "max_model_len": self.max_model_len,
                },
                "parallel_config": {
                    "tensor_parallel_size": self.tp_size,
                    "data_parallel_size": self.dp_size,
                    "enable_expert_parallel": True,
                    "pipeline_parallel_size": self.pp_size,
                },
                "scheduler_config": {"max_num_seqs": 256, "max_num_batched_tokens": 16384},
                "attention_config": {"backend": "FLASH_ATTN"},
                "compilation_config": {"mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_AND_PIECEWISE"},
                **({} if self.lora is None else {"lora_config": self.lora}),
            }
            return 200, {"vllm_env": env, "vllm_config": config}
        if (method, path) == ("GET", "/v1/models"):
            _, reply = super().answer(method, path, body)
            reply["data"] += [{"id": name, "parent": "fake-model"} for name in self.adapters]
            return 200, reply
        if method == "POST" and path in ("/v1/load_lora_adapter", "/v1/unload_lora_adapter"):
            return self._update_adapter(path, body)
        if (method, path) == ("POST", "/v1/chat/completions"):
            if body.get("tools") and not self.tool_call_parser:
                return 400, {"error": '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser'}
            token = "token_id:7" if self.returns_token_ids else "ok"
            choice = {"logprobs": {"content": [{"token": token, "logprob": -0.1}]}}
            return 200, {"choices": [choice], "prompt_token_ids": self.render_prompt(body)}
        if (method, path) == ("GET", "/version"):
            return 200, {} if self.version is None else {"version": self.version}
        if method == "POST" and path == "/v1/completions" and "prompt_logprobs" in (body or {}):
            # Prefill echo: one entry per prompt token (None for the first), keyed by token id.
            self.score_models.append(body["model"])
            prompt = body["prompt"]
            shift = self.prefill_shift(len(prompt))
            echo = [None] + [{str(tok): {"logprob": self.prefill_logprob(tok, shift)}} for tok in prompt[1:]]
            return 200, {"choices": [{"text": "", "prompt_logprobs": echo}]}
        if method == "POST" and path == "/init_weight_transfer_engine":
            init = body["init_info"]
            if unknown := set(init) - self.INIT_INFO_FIELDS:
                return 500, {"error": f"init_info carries fields the engine does not declare: {sorted(unknown)}"}
            address = (init["master_address"], init["master_port"], init["world_size"])
            for _ in range(self.world_size):
                threading.Thread(target=self._join_store, args=address, daemon=True).start()
            return 200, {}
        if method == "POST" and path == "/shutdown_weight_transfer_engine":
            return 200, {}
        if method == "POST" and path in ("/pause", "/resume"):
            self.paused = path == "/pause"
            return 200, {}
        if method == "POST" and path in ("/start_weight_update", "/finish_weight_update"):
            self.update_open = path == "/start_weight_update"
            return 200, {}
        if method == "POST" and path == "/update_weights":
            if unknown := set(body["update_info"]) - self.UPDATE_INFO_FIELDS:
                return 500, {"error": f"update_info carries fields the engine does not declare: {sorted(unknown)}"}
            return 200, {}
        return super().answer(method, path, body)

    def _update_adapter(self, path: str, body: dict) -> tuple[int, dict]:
        """vLLM's runtime adapter routes: a load reads the PEFT directory at ``lora_path``."""
        if not self.runtime_lora_updating:
            return 404, {"detail": "Not Found"}
        name = body["lora_name"]
        if path == "/v1/unload_lora_adapter":
            if self.adapters.pop(name, None) is None:
                return 404, {"error": {"message": f"The lora adapter '{name}' cannot be found."}}
            return 200, {}
        if self.lora is None:
            return 400, {"error": {"message": "LoRA is not enabled"}}
        if name in self.adapters:
            return 400, {"error": {"message": f"The lora adapter '{name}' has already been loaded."}}
        if not (pathlib.Path(body["lora_path"]) / "adapter_config.json").is_file():
            return 400, {"error": {"message": f"No adapter found for {body['lora_path']}"}}
        self.adapters[name] = body["lora_path"]
        return 200, {}

    def _join_store(self, host: str, port: int, world_size: int) -> None:
        store = TCPStore(
            host_name=host, port=port, world_size=world_size, is_master=False, timeout=timedelta(seconds=30)
        )
        self.joined_stores.append(store)

    def close(self) -> None:
        super().close()
        self.joined_stores.clear()


class _TensorUnpickler(pickle.Unpickler):
    """SGLang's SafeUnpickler narrowed to what a tensor dict needs; storage arrives as torch's own serialized bytes."""

    _ALLOWED = {
        ("builtins", "dict"),
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "BFloat16Storage"),
        ("torch", "bfloat16"),
    }

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return lambda data: torch.load(io.BytesIO(data), weights_only=True)
        if (module, name) not in self._ALLOWED:
            raise RuntimeError(f"Blocked unsafe global ({module}.{name}) during pickle deserialization")
        return super().find_class(module, name)


class FakeSGLangServer(FakeEngineServer):
    """SGLang's weight-update routes: tracks pause state, group names and the open session. Refuses a duplicate group
    name, the destroy of a group it does not hold, an update outside a session, a second begin, an end with no begin,
    and a parsed route with no JSON body, as the engine does."""

    CLIENT_CLASS = SGLangWeightSyncClient
    LOGPROBS_MODE = "sglang_default"
    _REQUEST_OBJECT_ROUTES = frozenset(
        {
            "/init_weights_update_group",
            "/destroy_weights_update_group",
            "/update_weights_from_distributed",
            "/begin_weight_update",
            "/end_weight_update",
            "/pause_generation",
            "/continue_generation",
            "/generate",
        }
    )

    def __init__(self):
        super().__init__()
        self.tp_size = 1
        self.dp_size = 1
        self.pp_size = 1
        self.attn_dp_size = 1
        self.moe_a2a_backend = "none"
        # The patch names the image reports beside its identity.
        self.image_patches: object = ["hyperconnection_mix_up"]
        # The message a weight update answers 400 with, as the engine does when its loader rejects a chunk.
        self.update_failure: str | None = None
        self.torch_compile = False
        # --max-queued-requests and --disaggregation-mode as /server_info reports them, unset by default.
        self.max_queued_requests: int | None = None
        self.disaggregation_mode = "null"
        self.groups: set[str] = set()
        self.session_open = False
        # Set to launch the server with --enable-lora; the facts /server_info then reports.
        self.lora: dict | None = None
        # Adapters loaded, by name: the config and the tensors each load carried.
        self.adapters: dict[str, tuple[dict, dict[str, torch.Tensor]]] = {}
        # The ``model`` of every chat completion, in arrival order.
        self.completion_models: list[str] = []
        # Whether the image answers return_flat_raw_output_top_logprobs; an older one ignores the field.
        self.flat_top_logprobs = True
        self.generate_lora_paths: list[str | None] = []
        # The launch facts /server_info reports for the frozen base.
        self.served_model_name = "org/policy"
        self.model_path = "/models/policy"
        self.revision: str | None = None

    def restart(self) -> None:
        """A process restart: the registry and the weight-update groups are gone."""
        self.adapters.clear()
        self.groups.clear()
        self.session_open = False
        self.paused = False

    def _load_adapter(self, body: dict) -> tuple[int, dict]:
        """Both load routes: the tensors of the request body, or the PEFT directory at ``lora_path``."""
        if self.lora is None:
            return 400, {"success": False, "error_message": "LoRA is not enabled. Please set `--enable-lora`."}
        if body["lora_name"] in self.adapters:
            return 400, {"success": False, "error_message": f"{body['lora_name']} is already loaded"}
        if "lora_path" in body:
            directory = pathlib.Path(body["lora_path"])
            if not (directory / "adapter_config.json").is_file():
                return 400, {"success": False, "error_message": f"Can't find 'adapter_config.json' at '{directory}'"}
            config = json.loads((directory / "adapter_config.json").read_text())
            tensors = load_file(directory / "adapter_model.safetensors")
        else:
            if len(body["serialized_named_tensors"]) < self.tp_size:
                reason = "one serialized copy per tensor-parallel rank is needed"
                return 500, {"success": False, "error_message": reason}
            raw = base64.b64decode(body["serialized_named_tensors"][self.tp_size - 1], validate=True)
            config, tensors = body["config_dict"], _TensorUnpickler(io.BytesIO(raw)).load()
        if config["r"] > self.lora["max_lora_rank"]:
            return 400, {"success": False, "error_message": "incompatible with the current LoRA memory pool"}
        self.adapters[body["lora_name"]] = (config, tensors)
        return 200, {"success": True}

    def answer(self, method: str, path: str, body: dict | None) -> tuple[int, dict] | None:
        if (method, path) == ("GET", "/v1/models"):
            _, reply = super().answer(method, path, body)
            reply["data"] += [{"id": name, "parent": "fake-model"} for name in self.adapters]
            return 200, reply
        if method == "POST" and path in ("/load_lora_adapter", "/load_lora_adapter_from_tensors"):
            return self._load_adapter(body)
        if (method, path) == ("POST", "/unload_lora_adapter"):
            if body["lora_name"] not in self.adapters:
                return 400, {"success": False, "error_message": f"{body['lora_name']} was never loaded"}
            del self.adapters[body["lora_name"]]
            return 200, {"success": True}
        if (method, path) == ("GET", "/server_info"):
            info = {
                "tp_size": self.tp_size,
                "dp_size": self.dp_size,
                "attn_dp_size": self.attn_dp_size,
                "pp_size": self.pp_size,
                "moe_a2a_backend": self.moe_a2a_backend,
                "moe_runner_backend": self.moe_backend,
                # SGLang reports a parser it has none of as null.
                "reasoning_parser": self.reasoning_parser or None,
                "tool_call_parser": self.tool_call_parser or None,
                "enable_return_routed_experts": self.captures_routing,
                "enable_torch_compile": self.torch_compile,
                "max_queued_requests": self.max_queued_requests,
                "disaggregation_mode": self.disaggregation_mode,
                "dtype": self.dtype,
                "quantization": self.quantization or None,
                "max_running_requests": 256,
                "attention_backend": "flashinfer",
                "served_model_name": self.served_model_name,
                "model_path": self.model_path,
                "revision": self.revision,
            }
            if self.toolkit_image:
                info["halo_patches"] = self.image_patches
            if self.lora is not None:
                info.update(enable_lora=True, **self.lora)
            return 200, info
        if method != "POST":
            return super().answer(method, path, body)
        if path in self._REQUEST_OBJECT_ROUTES and body is None:
            return 422, {"detail": "a request body is required"}
        if path == "/init_weights_update_group":
            if body["group_name"] in self.groups:
                return 500, {"message": f"group name {body['group_name']} has already been created"}
            self.groups.add(body["group_name"])
            return 200, {}
        if path == "/destroy_weights_update_group":
            if body["group_name"] not in self.groups:
                return 400, {"success": False, "message": SGLANG_NO_GROUP}
            self.groups.discard(body["group_name"])
            return 200, {"success": True, "message": "Succeeded to destroy custom process group."}
        if path in ("/pause_generation", "/continue_generation"):
            self.paused = path == "/pause_generation"
            return 200, {}
        if path in ("/begin_weight_update", "/end_weight_update"):
            opening = path == "/begin_weight_update"
            if self.session_open == opening:
                return 400, {"success": False, "message": SGLANG_SESSION_OPEN if opening else SGLANG_NO_SESSION}
            self.session_open = opening
            return 200, {"success": True, "message": "Success"}
        if path == "/update_weights_from_distributed":
            if not self.session_open:
                return 400, {"message": "must run between begin_weight_update() and end_weight_update()"}
            if body["group_name"] not in self.groups:
                return 400, {"message": f"weight update group {body['group_name']} is not registered"}
            if self.update_failure is not None:
                return 400, {"success": False, "message": self.update_failure}
            return 200, {}
        if path == "/flush_cache":
            return 200, {}
        if path == "/v1/chat/completions":
            self.completion_models.append(body.get("model"))
            _, _, adapter = (body.get("model") or "").partition(":")
            if adapter and adapter not in self.adapters:
                return 400, {
                    "object": "error",
                    "message": f"Got LoRA adapter that has never been loaded: {adapter}\n"
                    f"All loaded adapters: dict_keys({sorted(self.adapters)}).",
                    "type": "BadRequestError",
                    "param": None,
                    "code": 400,
                }
            choice = {"message": {"content": "x"}, "prompt_token_ids": self.render_prompt(body)}
            if body.get("top_logprobs") and body.get("return_flat_raw_output_top_logprobs") and self.flat_top_logprobs:
                ids, logps = candidate_distribution(body["top_logprobs"], 7)
                choice["meta_info"] = {
                    "output_token_logprobs": [[logps[0], 7, None]],
                    "output_top_logprobs_val_flat_b64": base64.b64encode(np.asarray(logps, "<f4").tobytes()).decode(),
                    "output_top_logprobs_idx_flat_b64": base64.b64encode(np.asarray(ids, "<i4").tobytes()).decode(),
                    "output_top_logprobs_val_flat_b64_dtype": "float32",
                    "output_top_logprobs_idx_flat_b64_dtype": "int32",
                    "output_top_logprobs_shape": [1, len(ids)],
                    "output_top_logprobs_null_prefix": 0,
                }
            return 200, {"choices": [choice]}
        if path == "/generate" and body.get("return_logprob"):
            self.generate_lora_paths.append(body.get("lora_path"))
            # [logprob, token_id, text] per input token from logprob_start_len; the window's first entry is its anchor
            # and carries None.
            shift = self.prefill_shift(len(body["input_ids"]))
            ids = body["input_ids"][body["logprob_start_len"] :]
            echo = [[None, ids[0], None]] + [[self.prefill_logprob(tok, shift), tok, None] for tok in ids[1:]]
            return 200, {"meta_info": {"input_token_logprobs": echo}}
        return super().answer(method, path, body)


def fake_server_class(client_class: type[WeightSyncClientBase]) -> type[FakeEngineServer]:
    for cls in FakeEngineServer.__subclasses__():
        if cls.CLIENT_CLASS is client_class:
            return cls
    raise KeyError(f"no fake engine server answers {client_class.__qualname__}")
