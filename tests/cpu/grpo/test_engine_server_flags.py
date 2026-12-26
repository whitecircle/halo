#!/usr/bin/env python
"""A server launched by hand can miss a flag the sync or the log-probs need, or run upstream's image, and every one of
those trains silently wrong. Both engines report the facts on ``/server_info``, so the preflight refuses before training
and a client refuses before forming a group."""

import ast
import json
import logging
import threading
import types

import pytest
from huggingface_hub import constants
from transformers import Qwen4ExpTextConfig, Qwen4MoeTextConfig

import scripts.training.grpo.environmental as environmental_script
from halo.models.families.qwen4_exp.releases import QWEN4_EXP_CLASSES, QWEN4_MOE_CLASSES
from halo.models.moe.family_specs import QWEN4_EXP
from halo.trainers.grpo.rollout.engine_preflight import ServerRequirements, verify_group_servers, verify_server_flags
from halo.weight_sync.clients.base import ServerFlags
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.clients.vllm import _IDENTITY_KEY, VLLMWeightSyncClient
from halo.weight_sync.group_eligibility import find_fleet_disagreement
from tests.common.fake_engines import FakeSGLangServer, FakeVLLMServer
from tests.common.ports import free_port
from tests.common.repo import REPO_ROOT, load_script_module

# Registered so the SGLang patch table's own ``from engine_source_patch import ...`` resolves, as in the image.
load_script_module("docker/engine_source_patch.py", register=True)

_ENV_SCRIPT = REPO_ROOT / "scripts/training/grpo/environmental.py"
_ONLINE_SCRIPT = REPO_ROOT / "scripts/training/grpo/online.py"


@pytest.fixture
def engine(request):
    server_cls, client_cls = request.param
    server = server_cls()
    yield server, client_cls
    server.close()


def _checkpoint(directory, **config) -> str:
    """A checkpoint directory holding only ``config`` as its ``config.json``, for a fake server to report serving."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe", **config}))
    return str(directory)


_FP8_CHECKPOINT = {"quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}


def _verify(server, client_cls, **needs) -> None:
    verify_server_flags(
        [server.url], ServerRequirements(**needs), backend=client_cls.BACKEND_KEY, connection_timeout=5.0
    )


_ENGINES_FIXTURE = pytest.mark.parametrize(
    "engine",
    [(FakeVLLMServer, VLLMWeightSyncClient), (FakeSGLangServer, SGLangWeightSyncClient)],
    ids=["vllm", "sglang"],
    indirect=True,
)


@_ENGINES_FIXTURE
def test_the_compose_recipe_passes(engine):
    server, client_cls = engine
    server.reasoning_parser, server.captures_routing = "family", True
    _verify(
        server,
        client_cls,
        is_moe=True,
        sends_tools=True,
        captures_routing=True,
        reasoning_consumers=("reasoning_price",),
        sampled_token_ids=True,
    )


@_ENGINES_FIXTURE
def test_an_upstream_server_is_refused_by_the_preflight_and_by_group_formation(engine):
    """Upstream takes the same routes at the same version, and its first update reverts the experts behind a 200."""
    server, client_cls = engine
    server.toolkit_image = False
    with pytest.raises(ValueError, match="toolkit's image"):
        _verify(server, client_cls, is_moe=False)
    client = client_cls(base_url=server.url)
    with pytest.raises(RuntimeError, match="toolkit's image"):
        client.require_engine_world_size()


@pytest.mark.parametrize("reported", [["gemma4_router_scale"], True], ids=["other-patches", "bare-flag"])
def test_an_sglang_image_without_the_mix_up_patch_is_refused_for_a_family_that_needs_it(reported):
    """An older image reports only its identity: its first mix caches the weight, so a push never reaches it."""
    server = FakeSGLangServer()
    try:
        server.image_patches = reported
        _verify(server, SGLangWeightSyncClient, is_moe=True)
        with pytest.raises(ValueError, match="lacks the hyperconnection_mix_up patch"):
            _verify(server, SGLangWeightSyncClient, is_moe=True, patches=frozenset({"hyperconnection_mix_up"}))
    finally:
        server.close()


def test_an_sglang_image_without_the_llava_patch_names_the_500_and_the_build():
    """An image without the patch fails every update with a 500, and the refusal names the release that has it and the
    build."""
    server = FakeSGLangServer()
    try:
        server.image_patches = ["hyperconnection_mix_up"]
        with pytest.raises(ValueError, match="lacks the llava_selected_processor patch") as refused:
            _verify(server, SGLangWeightSyncClient, is_moe=False, patches=frozenset({"llava_selected_processor"}))
        message = str(refused.value)
        assert "every update answers 500" in message and "published before Halo 1.3.0 lack it" in message, message
        assert "Pull the 1.3.0 SGLang image" in message, message
        assert "an image built from this tree (make build-sglang)" in message, message
        assert "part of the model keeps serving launch weights" not in message, message
    finally:
        server.close()


def test_an_sglang_image_with_the_mix_up_patch_passes_for_a_family_that_needs_it():
    server = FakeSGLangServer()
    try:
        _verify(server, SGLangWeightSyncClient, is_moe=True, patches=frozenset({"hyperconnection_mix_up"}))
    finally:
        server.close()


def test_each_family_needs_exactly_the_patches_the_image_names():
    """The client's requirements must be names the image's patch table reports: Flash-Next's mix-up loader, Qwen4's
    release patch beside it, and the Llava processor every ``mistral3`` update clears."""
    patch_names = load_script_module("docker/sglang/patches/patch_sglang.py").PATCH_NAMES
    assert {
        **dict.fromkeys(QWEN4_EXP_CLASSES.model_types, ("hyperconnection_mix_up",)),
        **dict.fromkeys(QWEN4_MOE_CLASSES.model_types, ("hyperconnection_mix_up", "qwen4_moe_release")),
        "mistral3": ("llava_selected_processor",),
    } == SGLangWeightSyncClient.REQUIRED_PATCHES
    assert set(QWEN4_EXP.model_types) <= SGLangWeightSyncClient.REQUIRED_PATCHES.keys()
    assert {name for names in SGLangWeightSyncClient.REQUIRED_PATCHES.values() for name in names} <= set(patch_names)


def test_a_qwen4_server_needs_the_release_patch_beside_the_mix_up_loader():
    """An image with Flash-Next's patch alone serves no qwen4_moe, or, reading the release another way, decodes its
    special reasoning and tool markers away; the image built from this tree reports both."""
    needs = frozenset(SGLangWeightSyncClient.REQUIRED_PATCHES[Qwen4MoeTextConfig.model_type])
    server = FakeSGLangServer()
    try:
        server.image_patches = ["hyperconnection_mix_up"]
        with pytest.raises(ValueError, match="lacks the qwen4_moe_release patch") as refused:
            _verify(server, SGLangWeightSyncClient, is_moe=True, patches=needs)
        assert "decodes its special </think> and <tool_call> markers away" in str(refused.value)
        assert "lacks the hyperconnection_mix_up patch" not in str(refused.value)
        server.image_patches = list(load_script_module("docker/sglang/patches/patch_sglang.py").PATCH_NAMES)
        _verify(server, SGLangWeightSyncClient, is_moe=True, patches=needs)
    finally:
        server.close()


@pytest.mark.parametrize(
    ("backend", "model_type", "patches"),
    [
        ("sglang", Qwen4MoeTextConfig.model_type, {"hyperconnection_mix_up", "qwen4_moe_release"}),
        ("sglang", Qwen4ExpTextConfig.model_type, {"hyperconnection_mix_up"}),
        ("vllm", Qwen4MoeTextConfig.model_type, set()),
    ],
    ids=["qwen4-sglang", "flash-next-sglang", "qwen4-vllm"],
)
def test_the_environmental_script_asks_the_server_for_every_patch_the_tower_needs(
    monkeypatch, backend, model_type, patches
):
    """Read off the trained tower's config, every name a spelling needs, never one of them alone."""
    monkeypatch.setattr(environmental_script, "efforts_by_level", lambda environment, **caps: {})
    monkeypatch.setattr(environmental_script, "pushes_base", lambda model, adapter_sync: True)
    model = types.SimpleNamespace(config=types.SimpleNamespace(model_type=model_type, num_experts=8))
    async_config = types.SimpleNamespace(
        rollout_backend=backend,
        rollout_adapter_sync=False,
        rollout_max_tokens=64,
        rollout_max_thinking_tokens=None,
        rollout_max_answer_tokens=None,
        rollout_max_episode_tokens=None,
        routing_replay="none",
        train_on_sampled_tokens=False,
        rollout_weight_precision="bf16",
        score_centering_top_k=None,
        reasoning_floor=0.0,
    )
    environment = types.SimpleNamespace(carry_reasoning=False, get_tools_schema=list, TOOLS_ARRIVE_ON_RESET=False)
    requirements = environmental_script.server_requirements(async_config, environment, model)
    assert requirements.patches == patches


# Ministral 3's llama-4 query scale start (``original_max_position_embeddings``).
_SCALE_START = 16384


@pytest.mark.parametrize(
    ("config_format", "window", "refused"),
    [("auto", 262144, True), ("hf", 262144, True), ("auto", None, True), ("hf", _SCALE_START, False)]
    + [("hf", _SCALE_START + 1, True), ("mistral", 262144, False)],
    ids=["auto", "hf", "auto-no-window", "hf-capped", "hf-one-past", "mistral"],
)
def test_a_vllm_server_not_known_to_scale_queries_is_held_to_the_scale_start(config_format, window, refused):
    """vLLM applies the llama-4 query scale only off a params.json config, and names its launch flag, not what ``auto``
    resolved to: only ``--config-format mistral`` is known scaled. A window that ends at the start serves no scaled
    position, and one more does."""
    server = FakeVLLMServer()
    try:
        server.config_format, server.max_model_len = config_format, window
        _verify(server, VLLMWeightSyncClient, is_moe=False)
        if refused:
            reach = "it reports no window" if window is None else f"its window of {window} reaches it"
            with pytest.raises(
                ValueError, match=f"--max-model-len {_SCALE_START}, or with --config-format mistral"
            ) as e:
                _verify(server, VLLMWeightSyncClient, is_moe=False, llama_4_scale_start=_SCALE_START)
            assert "not the route --config-format auto took" in str(e.value) and reach in str(e.value), str(e.value)
        else:
            _verify(server, VLLMWeightSyncClient, is_moe=False, llama_4_scale_start=_SCALE_START)
    finally:
        server.close()


# Devstral Small 2's start, which SGLang 0.5.22 does not read: it scales every ministral3 tower from 16,384.
_EARLIER_START = 8192


@pytest.mark.parametrize(
    ("start", "window", "refused"),
    [(_SCALE_START, None, False), (_SCALE_START, 262144, False), (_EARLIER_START, 262144, True)]
    + [
        (_EARLIER_START, None, True),
        (_EARLIER_START, _EARLIER_START, False),
        (_EARLIER_START, _EARLIER_START + 1, True),
    ],
    ids=["its-start", "its-start-long", "earlier", "earlier-no-window", "earlier-capped", "earlier-one-past"],
)
def test_sglang_is_held_only_to_a_scale_start_it_does_not_read(start, window, refused):
    """SGLang scales every ``ministral3`` tower from its default start, 16,384, which is Ministral 3's. A tower that
    starts earlier parts from the trainer there."""
    server = FakeSGLangServer()
    try:
        server.max_model_len = window
        if refused:
            with pytest.raises(
                ValueError, match=f"from position 16384 whatever its config holds.*--context-length {start}"
            ):
                _verify(server, SGLangWeightSyncClient, is_moe=False, llama_4_scale_start=start)
        else:
            _verify(server, SGLangWeightSyncClient, is_moe=False, llama_4_scale_start=start)
    finally:
        server.close()


@pytest.mark.parametrize("engine_cls", [FakeVLLMServer, FakeSGLangServer], ids=["vllm", "sglang"])
def test_servers_that_differ_in_window_or_query_scale_share_one_group(engine_cls, tmp_path):
    """Each server's own preflight holds its window and its query scale to the trained tower, and neither changes how a
    broadcast loads, so a fleet that differs in them forms one group, explicit or ``auto``."""
    servers = [engine_cls(), engine_cls()]
    try:
        for server, window in zip(servers, (32768, 65536), strict=True):
            server.model_path = _checkpoint(tmp_path)
            server.max_model_len = window
        if engine_cls is FakeVLLMServer:
            servers[1].config_format = "mistral"
        verify_group_servers(
            [s.url for s in servers], backend=engine_cls.CLIENT_CLASS.BACKEND_KEY, connection_timeout=5.0
        )
    finally:
        for server in servers:
            server.close()
    flags = [ServerFlags(toolkit_image=True, scales_llama_4_queries=scaled) for scaled in (False, True)]
    assert find_fleet_disagreement(["a", "b"], ["m", "m"], flags) is None


@pytest.mark.parametrize("script", [_ENV_SCRIPT, _ONLINE_SCRIPT], ids=["environmental", "online"])
def test_each_script_hands_the_preflight_the_scale_start(script):
    """A script that drops the keyword leaves a vLLM server that skips the scale unrefused."""
    requirements = [
        {k.arg: ast.unparse(k.value) for k in node.keywords}
        for node in ast.walk(ast.parse(script.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "ServerRequirements"
    ]
    assert [r.get("llama_4_scale_start") for r in requirements] == ["llama_4_query_scale_start(model.config)"]


@pytest.mark.parametrize(
    ("script", "backend"),
    [(_ENV_SCRIPT, "async_config.rollout_backend"), (_ONLINE_SCRIPT, "VLLM_BACKEND")],
    ids=["environmental", "online"],
)
def test_each_script_tells_the_preflight_a_tower_is_served_inside_its_composite(script, backend):
    """A script that drops the keyword leaves a sharded server unrefused for that push."""
    requirements = [
        {k.arg: ast.unparse(k.value) for k in node.keywords}
        for node in ast.walk(ast.parse(script.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "ServerRequirements"
    ]
    assert [r.get("composite_served") for r in requirements] == [f"is_composite_served(model.config, {backend})"]


@_ENGINES_FIXTURE
@pytest.mark.parametrize("axis", ["tp_size", "pp_size", "dp_size"])
def test_a_multi_rank_server_is_refused_only_for_a_tower_served_inside_its_composite(engine, axis):
    """Every push spelled as the composite has gone to a server of one rank: a tensor or pipeline split narrows each
    rank's names, and data-parallel ranks (expert-parallel ones among them) each hold their own copy or slice."""
    server, client_cls = engine
    composite_served = {"is_moe": True, "composite_served": True, "model_types": ("qwen4_moe_text",)}
    server.tp_size = 1
    _verify(server, client_cls, **composite_served)
    setattr(server, axis, 2)
    refusal = r"more than one rank \(\w+ 2\), and every push of a text tower .*qwen4_moe_text"
    with pytest.raises(ValueError, match=refusal):
        _verify(server, client_cls, **composite_served)
    _verify(server, client_cls, is_moe=True)


def test_a_report_that_cannot_be_read_does_not_stop_a_vllm_group_forming(caplog):
    """The route is not one a sync needs, so its failure refuses nothing, as in the preflights."""
    server = FakeVLLMServer()
    try:
        server.status["/server_info"] = 500
        client = VLLMWeightSyncClient(base_url=server.url)
        with caplog.at_level(logging.WARNING):
            assert client.require_engine_world_size() == 1
        assert "its image goes unchecked" in caplog.text
    finally:
        server.close()


@pytest.mark.parametrize("client_cls", [VLLMWeightSyncClient, SGLangWeightSyncClient], ids=["vllm", "sglang"])
def test_a_server_past_its_wait_names_the_knob(client_cls):
    """A server still loading past the wait is the common way to land here."""
    with pytest.raises(ConnectionError, match="rollout_connection_timeout, or vllm_server_timeout"):
        client_cls(base_url=f"http://127.0.0.1:{free_port()}", connection_timeout=0.0)


@_ENGINES_FIXTURE
def test_a_repacking_moe_backend_is_refused_on_a_moe_and_passes_on_a_dense_model(engine):
    server, client_cls = engine
    server.moe_backend = "auto"
    with pytest.raises(ValueError, match="repacks expert weights"):
        _verify(server, client_cls, is_moe=True)
    _verify(server, client_cls, is_moe=False)


@_ENGINES_FIXTURE
def test_a_quantized_server_is_refused_on_every_model(engine):
    server, client_cls = engine
    server.quantization = "fp8"
    for is_moe in (True, False):
        with pytest.raises(ValueError, match=r"weights are quantized \(fp8\)"):
            _verify(server, client_cls, is_moe=is_moe)


@_ENGINES_FIXTURE
def test_a_server_whose_weights_are_never_written_may_be_quantized_on_any_moe_runner(engine):
    """An adapter-synced policy over a base no push carries: the served release is only read."""
    server, client_cls = engine
    server.quantization, server.moe_backend = "modelopt_fp4", "auto"
    _verify(server, client_cls, is_moe=True, pushes_base=False)
    with pytest.raises(ValueError, match=r"weights are quantized \(modelopt_fp4\)"):
        _verify(server, client_cls, is_moe=True)


@_ENGINES_FIXTURE
def test_a_bf16_run_names_the_fp8_remedy_when_it_meets_a_quantized_server(engine):
    server, client_cls = engine
    server.quantization = "fp8"
    with pytest.raises(ValueError, match="rollout_weight_precision: fp8_block"):
        _verify(server, client_cls, is_moe=True)


@_ENGINES_FIXTURE
def test_an_fp8_run_accepts_an_fp8_server_and_refuses_every_other_format(engine, tmp_path):
    server, client_cls = engine
    server.model_path = _checkpoint(tmp_path)
    server.quantization = "fp8"
    _verify(server, client_cls, is_moe=True, weight_precision="fp8_block")
    for served, wording in (("", "serves bf16"), ("awq", "serves awq")):
        server.quantization = served
        with pytest.raises(ValueError, match=wording):
            _verify(server, client_cls, is_moe=True, weight_precision="fp8_block")


def _sglang_on(model_path: str) -> FakeSGLangServer:
    """An SGLang server launched without --quantization, which it reports as null, on the checkpoint at
    ``model_path``."""
    server = FakeSGLangServer()
    server.quantization, server.model_path = "", model_path
    return server


def test_sglang_reports_the_format_of_a_quantized_checkpoint_it_was_launched_on_without_the_flag(tmp_path):
    server = _sglang_on(_checkpoint(tmp_path, **_FP8_CHECKPOINT))
    try:
        with pytest.raises(ValueError, match=r"weights are quantized \(fp8\)"):
            _verify(server, SGLangWeightSyncClient, is_moe=True)
        _verify(server, SGLangWeightSyncClient, is_moe=True, weight_precision="fp8_block")
    finally:
        server.close()


def test_sglang_finds_the_checkpoint_of_a_snapshot_path_in_this_hosts_hub_cache(tmp_path, monkeypatch):
    """The server's cache sits elsewhere: the same repo and commit are read from this host's."""
    commit = "a" * 40
    _checkpoint(tmp_path / "models--org--policy" / "snapshots" / commit, **_FP8_CHECKPOINT)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    server = _sglang_on(f"/server/hf/hub/models--org--policy/snapshots/{commit}")
    try:
        with pytest.raises(ValueError, match=r"weights are quantized \(fp8\)"):
            _verify(server, SGLangWeightSyncClient, is_moe=True)
    finally:
        server.close()


def test_an_sglang_format_this_host_cannot_read_passes_a_bf16_run_and_refuses_an_fp8_one_naming_the_flag():
    server = _sglang_on("/server/only/checkpoint")
    try:
        _verify(server, SGLangWeightSyncClient, is_moe=True)
        with pytest.raises(ValueError, match="Launch it with --quantization fp8"):
            _verify(server, SGLangWeightSyncClient, is_moe=True, weight_precision="fp8_block")
        server.quantization = "fp8"
        _verify(server, SGLangWeightSyncClient, is_moe=True, weight_precision="fp8_block")
    finally:
        server.close()


@_ENGINES_FIXTURE
def test_an_fp8_run_still_needs_the_triton_moe_backend(engine):
    server, client_cls = engine
    server.quantization, server.moe_backend = "fp8", "auto"
    with pytest.raises(ValueError, match="repacks expert weights"):
        _verify(server, client_cls, is_moe=True, weight_precision="fp8_block")


@pytest.mark.parametrize(
    ("flag", "other"),
    [("dtype", "float16"), ("quantization", "fp8"), ("moe_backend", "auto"), ("reasoning_parser", "other")],
)
@pytest.mark.parametrize("server_cls", [FakeVLLMServer, FakeSGLangServer], ids=["vllm", "sglang"])
def test_servers_of_one_group_must_agree_on_every_launch_flag_that_changes_how_the_weights_load(
    server_cls, flag, other, tmp_path
):
    servers = [server_cls(), server_cls()]
    try:
        for server in servers:
            server.model_path = _checkpoint(tmp_path)
        urls = [server.url for server in servers]
        backend = server_cls.CLIENT_CLASS.BACKEND_KEY
        verify_group_servers(urls, backend=backend, connection_timeout=5.0)
        setattr(servers[1], flag, other)
        with pytest.raises(ValueError, match=f"disagree on their {flag}"):
            verify_group_servers(urls, backend=backend, connection_timeout=5.0)
    finally:
        for server in servers:
            server.close()


def test_strict_tool_calling_is_refused_only_where_a_request_carries_tools():
    server = FakeVLLMServer()
    try:
        server.strict_tool_calling = True
        with pytest.raises(ValueError, match="VLLM_ENFORCE_STRICT_TOOL_CALLING"):
            _verify(server, VLLMWeightSyncClient, is_moe=False, sends_tools=True)
        _verify(server, VLLMWeightSyncClient, is_moe=False)
    finally:
        server.close()


@_ENGINES_FIXTURE
def test_a_server_with_no_tool_parser_is_refused_only_where_the_environment_sends_tools(engine):
    """vLLM answers a tool-bearing request 400 without one; SGLang's auto disables it with one log line, and every
    episode then scores alike with no error."""
    server, client_cls = engine
    server.tool_call_parser = ""
    with pytest.raises(ValueError, match="serves no tool parser"):
        _verify(server, client_cls, is_moe=False, sends_tools=True)
    _verify(server, client_cls, is_moe=False)


@_ENGINES_FIXTURE
def test_a_missing_reasoning_parser_is_refused_only_where_the_run_reads_reasoning(engine):
    server, client_cls = engine
    with pytest.raises(ValueError, match="no reasoning parser.*reasoning_floor"):
        _verify(server, client_cls, is_moe=False, reasoning_consumers=("reasoning_floor",))
    _verify(server, client_cls, is_moe=False)


@_ENGINES_FIXTURE
def test_routing_replay_needs_the_capture_flag(engine):
    server, client_cls = engine
    with pytest.raises(ValueError, match="--enable-return-routed-experts"):
        _verify(server, client_cls, is_moe=True, captures_routing=True)
    _verify(server, client_cls, is_moe=True)


def test_routing_replay_under_torch_compile_is_refused():
    server = FakeSGLangServer()
    try:
        server.captures_routing, server.torch_compile = True, True
        with pytest.raises(ValueError, match="--enable-torch-compile"):
            _verify(server, SGLangWeightSyncClient, is_moe=True, captures_routing=True)
        _verify(server, SGLangWeightSyncClient, is_moe=True)
    finally:
        server.close()


@pytest.mark.parametrize("pushes_base", [True, False], ids=["weight-push", "adapter-sync"])
@pytest.mark.parametrize("a2a_backend", ["nixl", "mooncake", "mori", "flashinfer", "pplx"])
def test_routing_replay_under_attention_dp_is_refused_on_an_a2a_backend_that_misreads_the_routes(
    a2a_backend, pushes_base
):
    """SGLang 0.5.22 reads a rank's captured routes at its offset in the gathered batch, which such a backend's
    rank-local capture does not fill: every rank above 0 returns other tokens' routes, whether or not the run pushes
    the base. The refusal names the flag."""
    server = FakeSGLangServer()
    try:
        server.captures_routing, server.attn_dp_size, server.moe_a2a_backend = True, 2, a2a_backend
        with pytest.raises(ValueError, match="routing_replay: rollout with attention data parallelism") as refused:
            _verify(server, SGLangWeightSyncClient, is_moe=True, captures_routing=True, pushes_base=pushes_base)
        message = str(refused.value)
        assert f"--moe-a2a-backend {a2a_backend}:" in message, message
        assert "Serve with --moe-a2a-backend none, the default, or --attn-dp-size 1" in message, message
        _verify(server, SGLangWeightSyncClient, is_moe=True)
    finally:
        server.close()


@pytest.mark.parametrize(
    ("attn_dp_size", "a2a_backend"),
    [(2, "none"), (2, "deepep"), (2, "deepep_v2"), (1, "nixl")],
    ids=["gathered", "deepep", "deepep-v2", "no-attention-dp"],
)
def test_routing_replay_passes_where_the_routes_read_back_from_the_rows_captured(attn_dp_size, a2a_backend):
    server = FakeSGLangServer()
    try:
        server.captures_routing, server.attn_dp_size, server.moe_a2a_backend = True, attn_dp_size, a2a_backend
        _verify(server, SGLangWeightSyncClient, is_moe=True, captures_routing=True)
    finally:
        server.close()


def test_an_sglang_reply_without_the_a2a_backend_passes_routing_replay_unread(monkeypatch):
    """A field the reply does not carry reads as unread, as every launch flag the preflight reads does."""
    server = FakeSGLangServer()
    try:
        server.captures_routing, server.attn_dp_size, server.moe_a2a_backend = True, 2, "nixl"
        original = server.answer

        def without_a2a_backend(method, path, body):
            answered = original(method, path, body)
            if path == "/server_info":
                answered[1].pop("moe_a2a_backend")
            return answered

        monkeypatch.setattr(server, "answer", without_a2a_backend)
        _verify(server, SGLangWeightSyncClient, is_moe=True, captures_routing=True)
    finally:
        server.close()


def test_a_queue_cap_or_disaggregation_on_sglang_is_refused():
    """A weight push pauses SGLang by re-queuing every running request, which a full --max-queued-requests queue
    aborts; a disaggregated prefill server keeps its chunked request through the pause and fails the cache flush."""
    server = FakeSGLangServer()
    try:
        _verify(server, SGLangWeightSyncClient, is_moe=False)
        server.max_queued_requests = 64
        with pytest.raises(ValueError, match="caps its waiting queue at 64"):
            _verify(server, SGLangWeightSyncClient, is_moe=False)
        server.max_queued_requests, server.disaggregation_mode = None, "prefill"
        with pytest.raises(ValueError, match="disaggregated as prefill"):
            _verify(server, SGLangWeightSyncClient, is_moe=False)
    finally:
        server.close()


def test_a_vllm_server_without_token_ids_is_refused_under_train_on_sampled_tokens():
    server = FakeVLLMServer()
    try:
        server.returns_token_ids = False
        with pytest.raises(ValueError, match="--return-tokens-as-token-ids"):
            _verify(server, VLLMWeightSyncClient, is_moe=False, sampled_token_ids=True)
        _verify(server, VLLMWeightSyncClient, is_moe=False)
    finally:
        server.close()


@_ENGINES_FIXTURE
def test_a_reply_missing_a_flag_passes_with_it_unread(engine, monkeypatch):
    """A renamed upstream field must not refuse a good server; the image identity is the one field a server owes. A
    reply without ``config_format`` leaves the query scale unread, so it holds no server to the scale's start."""
    server, client_cls = engine
    original = server.answer

    def bare(method, path, body):
        if path != "/server_info":
            return original(method, path, body)
        if client_cls is VLLMWeightSyncClient:
            identity = {"vllm_env": {_IDENTITY_KEY: server.identity}}
        else:
            identity = {"halo_patches": True}
        return 200, {"tp_size": 1, **identity}

    monkeypatch.setattr(server, "answer", bare)
    _verify(
        server,
        client_cls,
        is_moe=True,
        captures_routing=True,
        reasoning_consumers=("reasoning_floor",),
        sends_tools=True,
        llama_4_scale_start=_SCALE_START,
    )


@pytest.mark.parametrize("script", [_ENV_SCRIPT, _ONLINE_SCRIPT], ids=["environmental", "online"])
def test_each_script_runs_the_flag_preflight(script):
    calls = [
        node
        for node in ast.walk(ast.parse(script.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "verify_server_flags"
    ]
    assert len(calls) == 1


def test_the_environmental_script_hands_the_preflight_the_patches_the_model_needs():
    """A script that drops the keyword leaves an image without a family's patch unrefused."""
    requirements = [
        {k.arg: ast.unparse(k.value) for k in node.keywords}
        for node in ast.walk(ast.parse(_ENV_SCRIPT.read_text()))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "ServerRequirements"
    ]
    assert any("required_patches" in r.get("patches", "") for r in requirements)


_LAUNCH_FACTS = {
    FakeVLLMServer: {
        "tensor_parallel_size": 8,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "expert_parallel": True,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 16384,
        "attention_backend": "FLASH_ATTN",
        "compilation_mode": "VLLM_COMPILE",
        "cudagraph_mode": "FULL_AND_PIECEWISE",
        "enable_lora": False,
        "runtime_adapter_routes": True,
    },
    FakeSGLangServer: {
        "tp_size": 1,
        "dp_size": 1,
        "attn_dp_size": 1,
        "pp_size": 1,
        "moe_a2a_backend": "none",
        "max_running_requests": 256,
        "attention_backend": "flashinfer",
    },
}


@pytest.mark.parametrize("server_cls", [FakeVLLMServer, FakeSGLangServer], ids=["vllm", "sglang"])
def test_the_launch_facts_a_server_reports_are_read_and_a_fact_it_lacks_is_left_out(server_cls):
    server = server_cls()
    try:
        flags = server_cls.CLIENT_CLASS(base_url=server.url).read_server_flags()
    finally:
        server.close()
    assert dict(flags.extras) == _LAUNCH_FACTS[server_cls]


@_ENGINES_FIXTURE
def test_the_launch_line_carries_every_servers_facts_and_names_one_that_did_not_answer(engine, caplog):
    server, client_cls = engine
    silent = type(server)()
    silent.status["/server_info"] = 500
    try:
        with caplog.at_level(logging.INFO):
            verify_server_flags(
                [server.url, silent.url],
                ServerRequirements(is_moe=False),
                backend=client_cls.BACKEND_KEY,
                connection_timeout=5.0,
            )
    finally:
        silent.close()
    launch_lines = [
        r.getMessage()
        for r in caplog.records
        if r.getMessage().startswith("Rollout server") and "launch flags" in r.getMessage()
    ]
    [served] = [line for line in launch_lines if server.url in line]
    [unanswered] = [line for line in launch_lines if silent.url in line]
    assert "extras=" in served and "'attention_backend'" in served
    assert "unread" in unanswered


@_ENGINES_FIXTURE
def test_the_servers_are_probed_at_once(engine):
    """Every server's /server_info is reached while the first is still unanswered, which a loop over the servers
    cannot do."""
    server, client_cls = engine
    others = [type(server)() for _ in range(2)]
    servers = [server, *others]
    for each in servers:
        each.hold.add("/server_info")
    failures: list[BaseException] = []

    def run() -> None:
        try:
            verify_server_flags(
                [each.url for each in servers],
                ServerRequirements(is_moe=False),
                backend=client_cls.BACKEND_KEY,
                connection_timeout=5.0,
            )
        except BaseException as e:  # reported below, on the test thread
            failures.append(e)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        for each in servers:
            each.wait_for_request("GET /server_info", timeout=10.0)
    finally:
        for each in servers:
            each.release()
        thread.join(timeout=30.0)
        for each in others:
            each.close()
    assert not failures, failures


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
