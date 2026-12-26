#!/usr/bin/env python
"""The SGLang image's edit table must rewrite exactly the upstream code it names and refuse anything else.
Fixtures are the pin's verbatim upstream code; replace-once mechanics are pinned in ``test_engine_source_patch.py``."""

import copy
import textwrap
import types

import pytest

from tests.common.qwen4_moe_release import load_record as load_qwen4_release_record
from tests.common.repo import REPO_ROOT, load_script_module

# Registered so the table's own ``from engine_source_patch import ...`` resolves, as in the image.
load_script_module("docker/engine_source_patch.py", register=True)
patches = load_script_module("docker/sglang/patches/patch_sglang.py")

# sglang 0.5.22 srt/models/glm4_moe_lite.py, class Glm4MoeLiteGate (the glm4_moe.py gate differs
# only by an ``is_nextn`` argument the check does not read).
GLM_GATE = """class Glm4MoeLiteGate(nn.Module):
    def __init__(
        self,
        config,
        prefix: str = "",
        is_nextn: bool = False,
    ):
        super().__init__()
        self.is_nextn = is_nextn
        self.weight = nn.Parameter(
            torch.empty(
                (config.n_routed_experts, config.hidden_size), dtype=torch.float32
            )
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty((config.n_routed_experts), dtype=torch.float32)
        )

    def forward(self, hidden_states):
        logits = F.linear(hidden_states.to(torch.float32), self.weight, None)
        return logits
"""

# The gate's weight declared in the default dtype, as sglang 0.5.17 shipped it.
_GLM_WEIGHT_DEFAULT_DTYPE = """        self.weight = nn.Parameter(
            torch.empty((config.n_routed_experts, config.hidden_size))
        )
"""

# The same gate as sglang 0.5.17 shipped it, caching an fp32 copy of the weight on its first forward.
GLM_GATE_CACHING = """class Glm4MoeLiteGate(nn.Module):
    def __init__(
        self,
        config,
        prefix: str = "",
        is_nextn: bool = False,
    ):
        super().__init__()
        self.is_nextn = is_nextn
        self.weight = nn.Parameter(
            torch.empty((config.n_routed_experts, config.hidden_size))
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty((config.n_routed_experts), dtype=torch.float32)
        )
        # GLM requires FP32 gate projection; cache to avoid per-forward cast.
        # FIXME: if gate weight is updated at runtime (e.g. expert rebalancing), _weight_fp32 must be invalidated.
        self.register_buffer("_weight_fp32", None, persistent=False)

    def forward(self, hidden_states):
        if self._weight_fp32 is None:
            self._weight_fp32 = self.weight.data.to(torch.float32)
        logits = F.linear(hidden_states.to(torch.float32), self._weight_fp32, None)
        return logits
"""

# sglang 0.5.22 srt/models/gemma4_causal.py, the Gemma4Router lines the rewrite touches.
GEMMA4_ROUTER = '''from sglang.srt.model_loader.weight_utils import default_weight_loader


class Gemma4Router(nn.Module):
    def __init__(self, config, prefix: str = ""):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.norm = Gemma4RMSNorm(
            self.hidden_size, eps=config.rms_norm_eps, with_scale=False
        )
        # Per-dimension learned scale, applied after norm + root_size
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        self._scale_fused = False

    def fuse_scale(self):
        """Fold scale * root_size into norm.weight so forward needs no extra mul."""
        fused = (self.scale * self.root_size).to(self.norm.weight.dtype)
        self.norm.weight.data.copy_(fused)
        self._scale_fused = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw router logits [T, E]."""
        if not self._scale_fused:
            self.fuse_scale()
        x = self.norm(x)
        router_logits, _ = self.proj(x)
        return router_logits
'''

# sglang 0.5.22 srt/managers/scheduler_components/batch_result_processor.py, the skip at the head of
# the process_batch_result_prefill loop body (its hidden-state capture elided).
PREFILL_LOOP = """                if (
                    req.finished() and req.inflight_middle_chunks <= 0
                ) or req.is_retracted:
                    # Decode req in a mixed batch, or a retracted req. Keep an
                    # aborted middle chunk in the chunked branch long enough to
                    # drain its accounting without streaming it.
                    continue

                if req.inflight_middle_chunks <= 0:
                    req.time_stats.set_prefill_finished_time()
"""

# sglang 0.5.22 srt/managers/scheduler_components/batch_result_processor.py, the head of
# _handle_finish_state_updated_req (its lookahead assertion cut to the condition).
DECODE_CHECKPOINT = """        lazy = get_exec().mamba.enable_mamba_extra_buffer_lazy
        known_mamba_boundary = None
        completed_mamba_boundary = None
        lookahead = 0
        if batch.mamba_track_mask_cpu is not None:
            completed_mamba_boundary = bool(batch.mamba_track_mask_cpu[i])
            lookahead = req.decode_batch_idx - batch.mamba_decode_batch_idx_cpu[i]
            assert lookahead in (0, 1)
            if lookahead == 0:
                known_mamba_boundary = bool(batch.mamba_track_mask_cpu[i])
            else:
                known_mamba_boundary = bool(batch.mamba_track_mask_next_cpu[i])

            if completed_mamba_boundary and not lazy:
                req.kv.mamba_last_track_idx = batch.mamba_track_buffer_indices[i]
                # The slot that stops being the latest still holds its
                # checkpoint; name it so a short key can fall back to it.
                req.kv.mamba_prev_track_seqlen = req.kv.mamba_last_track_seqlen
                req.kv.mamba_last_track_seqlen = req.kv.kv_committed_len - lookahead
            elif (
                req.finished()
                and lazy
                and lookahead == 1
                and known_mamba_boundary
                and req.kv.mamba_next_track_idx == req.kv.mamba_last_track_idx
            ):
                req.mamba_lazy_checkpoint = False

        # Called here (after update_finish_state) so req.finished() is valid
        # for mamba_lazy_post_decode_at_boundary inside.
        should_update = completed_mamba_boundary if lazy else known_mamba_boundary
        if should_update is None or should_update:
            self._mamba_prefix_cache_update(
                req,
                batch,
                result,
                i,
                known_boundary=not lazy and known_mamba_boundary is True,
            )
"""
BATCH_RESULT = PREFILL_LOOP + DECODE_CHECKPOINT

# sglang 0.5.22 srt/function_call/function_call_parser.py, the tail of FunctionCallParser.__init__.
FUNCTION_CALL_PARSER_INIT = """            detector = detector_class(**kwargs)
        else:
            raise ValueError(f"Unsupported tool_call_parser: {tool_call_parser}")

        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = not any(
                tool.function.strict for tool in tools
            )
        if isinstance(tool_choice, dict):
            tool_choice = ToolChoice(function={"name": tool_choice["name"]})
"""

# sglang 0.5.22 srt/utils/common.py, build_server_info.
BUILD_SERVER_INFO = """    result = server_args.resolved_dict()
    result["launch_command"] = server_args.launch_command
    result.update(scheduler_info)
"""


# sglang 0.5.22 srt/layers/hyperconnection.py, GatedResidual.__init__ (excerpt).
HYPERCONNECTION = """            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            self._mix_up_weight_padded = None

        self._gate_stream = None
        if use_combine:
            self.block_inject_weight = nn.Linear(
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

    def mix(
"""


# sglang 0.5.22 srt/managers/tokenizer_control_mixin.py: the eviction inside load_lora_adapter, then the tail of
# unload_lora_adapter, the explicit route.
LORA_CONTROL = """                        unload_result = await self._unload_lora_adapter_locked(
                            UnloadLoRAAdapterReqInput(lora_name=lru_lora_name)
                        )
                        if not unload_result.success:
                            raise ValueError(
                                f"Error while unloading LRU LoRA adapter '{lru_lora_name}': "
                                f"{unload_result.error_message}"
                            )
                        del result.loaded_adapters[lru_lora_name]

                return result
        except ValueError as e:
            return LoadLoRAAdapterReqOutput(
                success=False,
                error_message=str(e),
            )
            logger.info(
                "Start unload Lora adapter. Lora name=%s",
                obj.lora_name,
            )

            async with self.lora_update_lock:
                return await self._unload_lora_adapter_locked(obj)
        except ValueError as e:
            return UnloadLoRAAdapterReqOutput(success=False, error_message=str(e))
"""


# sglang 0.5.22 srt/multimodal/processors/llava.py, class LlavaMultimodalProcessor.
LLAVA_PROCESSOR = """class LlavaMultimodalProcessor(BaseMultimodalProcessor):
    \"\"\"
    This is a wrapper class used to identify the multimodal processor for Llava architectures' vision model.
    \"\"\"

    models = [LlavaForConditionalGeneration, Mistral3ForConditionalGeneration]

    def _get_sgl_processor_cls(self, model_type: str):
        if model_type == "clip_vision_model":
            return LlavaImageProcessor
        if hf_name := HF_MAPPING_NAMES.get(model_type):
            sgl_mm_processor_set = sgl_mm_processor_utils.PROCESSOR_MAPPING.values()
            sgl_processor_cls = list(
                filter(lambda p: p.__name__ == hf_name, sgl_mm_processor_set)
            )
            if sgl_processor_cls:
                return sgl_processor_cls[0]
        raise ValueError(
            f"Cannot find corresponding multimodal processor registered in sglang for model type `{model_type}`"
        )

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        assert hasattr(hf_config, "vision_config")
        assert hasattr(hf_config, "text_config")
        self.vision_config = hf_config.vision_config
        self.text_config = hf_config.text_config
        self.hf_config = hf_config

        if vision_type := getattr(self.vision_config, "model_type"):
            self.inner = self._get_sgl_processor_cls(vision_type)(
                hf_config, server_args, _processor, *args, **kwargs
            )
        else:
            raise ValueError(
                f"Required `vision_config.model_type` is not found in hf_config: `{hf_config}`"
            )

    async def process_mm_data_async(self, *args, **kwargs):
        return await self.inner.process_mm_data_async(*args, **kwargs)
"""

# sglang 0.5.22 srt/configs/qwen4_exp.py, class Qwen4ExpConfig, the module's last class (its constructor cut to its
# last two statements).
QWEN4_EXP_CONFIG = """class Qwen4ExpConfig(PretrainedConfig):
    model_type = "qwen4_exp"
    sub_configs = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        tie_word_embeddings=False,
        rope_parameters=None,
        **kwargs,
    ):
        self.rope_parameters = rope_parameters or getattr(
            self.text_config, "rope_parameters", {}
        )
        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)
"""

# sglang 0.5.22 srt/utils/hf_transformers/common.py: the import the registration's import follows, and the loop that
# registers the config registry with AutoConfig.
CONFIG_REGISTRY = """from sglang.srt.configs.internvl import InternVLChatConfig
from sglang.srt.utils import get_bool_env_var, logger, lru_cache_frozenset

for name, cls in _CONFIG_REGISTRY.items():
    try:
        AutoConfig.register(name, cls)
    except ValueError as e:
        err = str(e).lower()
        if "already registered" not in err and "already used" not in err:
            logger.warning("Failed to register config %s: %s", name, e)

# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema. Register it
"""

# sglang 0.5.22 srt/entrypoints/openai/serving_chat.py: the Gemma 4 flag of OpenAIServingChat.__init__, and the lines of
# a chat request's preparation that keep special tokens in its decoded text.
SERVING_CHAT = """        self.is_gemma4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            in ("gemma4", "gemma4_unified")
        )

        # GptOss model needs to keep special tokens for harmony parsing
        if self.is_gpt_oss or self.is_gemma4:
            request.skip_special_tokens = False
"""


def _patched(text, path):
    for edit in patches.EDITS:
        if edit.path == path:
            text = edit.apply(text)
    return text


def _verify(text, path):
    for edit in patches.EDITS:
        if edit.path == path:
            edit.verify(text)


def test_the_pinned_glm_gate_reads_its_weight_live():
    patches.verify_glm_gate(GLM_GATE, "glm4_moe_lite.py")


def test_gemma4_scale_loader_releases_the_fold_latch():
    patched = _patched(GEMMA4_ROUTER, patches._GEMMA4_ROUTER_FILE)
    assert "self.scale.weight_loader = self._load_scale" in patched
    loader = patched.split("def _load_scale")[1].split("def fuse_scale")[0]
    assert "default_weight_loader(param, loaded_weight)" in loader
    assert "self._scale_fused = False" in loader
    _verify(patched, patches._GEMMA4_ROUTER_FILE)


def test_the_prefill_skip_steps_over_the_skipped_requests_log_probs():
    patched = _patched(BATCH_RESULT, patches._BATCH_RESULT_FILE)
    skip_branch = patched.split("or req.is_retracted:")[1].split("continue")[0]
    assert "if batch.return_logprob:" in skip_branch
    assert "logprob_pt += (" in skip_branch
    assert "calculate_num_input_logprobs(" in skip_branch
    assert "extend_input_len_per_req[i]" in skip_branch and "extend_logprob_start_len_per_req[i]" in skip_branch
    _verify(patched, patches._BATCH_RESULT_FILE)


def _slot_rotations(source: str, *, wrote: bool | None, next_writes: bool, lookahead: int, lazy: bool) -> int:
    """How often one decode result rotates its request's checkpoint slot, run over the pinned lines with stand-ins:
    ``wrote`` is whether the launch wrote a boundary state (None under speculative decoding, which masks nothing)."""
    rotations = []
    kv = types.SimpleNamespace(
        mamba_last_track_idx=1, mamba_next_track_idx=0, mamba_last_track_seqlen=None, kv_committed_len=512
    )
    batch = types.SimpleNamespace(
        mamba_track_mask_cpu=None if wrote is None else [wrote],
        mamba_track_mask_next_cpu=[next_writes],
        mamba_decode_batch_idx_cpu=[7],
        mamba_track_buffer_indices=[0],
    )
    names = {
        "get_exec": lambda: types.SimpleNamespace(mamba=types.SimpleNamespace(enable_mamba_extra_buffer_lazy=lazy))
    }
    body = "def run(self, req, batch, result, i):\n" + source
    exec(compile(body, patches._BATCH_RESULT_FILE, "exec"), names)  # noqa: S102 - the pinned lines over stand-ins
    names["run"](
        types.SimpleNamespace(_mamba_prefix_cache_update=lambda *args, **kwargs: rotations.append(args)),
        types.SimpleNamespace(kv=kv, decode_batch_idx=7 + lookahead, finished=lambda: False),
        batch,
        None,
        0,
    )
    return len(rotations)


@pytest.mark.parametrize("lazy", [False, True], ids=["extra_buffer", "extra_buffer_lazy"])
def test_a_checkpoint_slot_rotates_on_the_result_of_the_launch_that_wrote_it(lazy):
    """A boundary launch and the one before it are each read with the next decode in flight or, after a prefill,
    without it. Upstream's guess rotates the slot twice or never across the pair; the patch rotates it at the write."""
    patched = _patched(BATCH_RESULT, patches._BATCH_RESULT_FILE).split(PREFILL_LOOP.splitlines()[-1] + "\n")[1]

    def across_the_pair(source, before, boundary):
        return (
            _slot_rotations(source, wrote=False, next_writes=True, lookahead=before, lazy=lazy),
            _slot_rotations(source, wrote=True, next_writes=False, lookahead=boundary, lazy=lazy),
        )

    orders = [(1, 1), (1, 0), (0, 1), (0, 0)]
    assert [across_the_pair(patched, *order) for order in orders] == [(0, 1)] * 4
    if not lazy:
        upstream = [across_the_pair(DECODE_CHECKPOINT, *order) for order in orders]
        assert upstream == [(1, 0), (1, 1), (0, 0), (0, 1)], "premise"
    assert _slot_rotations(patched, wrote=None, next_writes=False, lookahead=0, lazy=lazy) == 1, "speculative decoding"


def test_the_checkpoint_edits_refuse_the_unpatched_file():
    half = next(e for e in patches.EDITS if e.what == "decode checkpoint publication").apply(BATCH_RESULT)
    prefill_only = next(e for e in patches.EDITS if e.what == "prefill result skip").apply(half)
    with pytest.raises(SystemExit, match="decode checkpoint rotation: the post-image is not in place"):
        _verify(prefill_only, patches._BATCH_RESULT_FILE)


def test_the_glm47_parser_builds_no_full_assistant_grammar():
    """The grammar masks the sampler the trainer's log-probs never see; off the flag, the detector's default holds."""
    patched = _patched(FUNCTION_CALL_PARSER_INIT, patches._FUNCTION_CALL_PARSER_FILE)
    assert "use_full_assistant_constraint" not in patched
    assert "raise ValueError" in patched and "if isinstance(tool_choice, dict):" in patched
    _verify(patched, patches._FUNCTION_CALL_PARSER_FILE)


def test_server_info_names_the_image_for_the_trainer_to_read():
    """The client refuses a server without this key, as upstream takes the same routes with none of these edits."""
    patched = _patched(BUILD_SERVER_INFO, patches._SERVER_INFO_FILE)
    assert f'result["halo_patches"] = {list(patches.PATCH_NAMES)!r}' in patched
    _verify(patched, patches._SERVER_INFO_FILE)
    with pytest.raises(SystemExit, match="server_info image identity: the post-image is not in place"):
        _verify(BUILD_SERVER_INFO, patches._SERVER_INFO_FILE)


def test_the_mix_up_weight_loader_rewrites_the_padded_copy_in_place():
    """The padded copy is built once and never rebuilt, so the loader rewrites it in place, never rebinds it."""
    patched = _patched(HYPERCONNECTION, patches._HYPERCONNECTION_FILE)
    assert "self.input_mix_weight_up.weight.weight_loader = self._load_mix_up_weight" in patched
    loader = patched.split("def _load_mix_up_weight")[1].split("def mix")[0]
    assert "param.data.copy_(loaded_weight)" in loader
    assert "self._mix_up_weight_padded.copy_(permute_pad_up_weight(param, self.hc_count))" in loader
    assert "self._mix_up_weight_padded =" not in loader
    _verify(patched, patches._HYPERCONNECTION_FILE)
    with pytest.raises(SystemExit, match="hyper-connection mix-up loader hook: the post-image is not in place"):
        _verify(HYPERCONNECTION, patches._HYPERCONNECTION_FILE)


def test_an_explicit_unload_forgets_the_name_an_eviction_keeps():
    """A request naming an unregistered adapter loads it back from ``lora_ref_cache``: an evicted one must come back,
    one the trainer retired must not."""
    patched = _patched(LORA_CONTROL, patches._LORA_CONTROL_FILE)
    eviction, explicit = patched.split('"Start unload Lora adapter. Lora name=%s"')
    assert "lora_ref_cache" not in eviction
    forget = explicit.split("result = await self._unload_lora_adapter_locked(obj)")[1].split("return result")[0]
    assert (
        forget
        == "\n                if result.success:\n                    self.lora_ref_cache.pop(obj.lora_name, None)\n                "
    )
    _verify(patched, patches._LORA_CONTROL_FILE)
    with pytest.raises(SystemExit, match="LoRA unload forgets the name: the post-image is not in place"):
        _verify(LORA_CONTROL, patches._LORA_CONTROL_FILE)


def _llava_processor_class(source):
    """The class ``source`` defines, over stand-ins for its module's names: a base that builds the preprocess cache
    every update clears, and the CLIP processor a Mistral 3 or Llava vision tower selects."""

    class BaseMultimodalProcessor:
        def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
            self.mm_preprocess_cache = {}

    class LlavaImageProcessor(BaseMultimodalProcessor):
        pass

    names = {
        "BaseMultimodalProcessor": BaseMultimodalProcessor,
        "LlavaImageProcessor": LlavaImageProcessor,
        "LlavaForConditionalGeneration": object,
        "Mistral3ForConditionalGeneration": object,
        "HF_MAPPING_NAMES": {},
        "sgl_mm_processor_utils": types.SimpleNamespace(PROCESSOR_MAPPING={}),
    }
    exec(compile(source, "llava.py", "exec"), names)  # noqa: S102 - the pinned upstream class, run over stand-ins
    return names["LlavaMultimodalProcessor"], LlavaImageProcessor


def _construct(processor_cls):
    vision = types.SimpleNamespace(model_type="clip_vision_model")
    config = types.SimpleNamespace(vision_config=vision, text_config=types.SimpleNamespace())
    return processor_cls(config, server_args=None, _processor=None)


def test_the_llava_wrapper_returns_the_processor_it_selects():
    """Every update and /flush_cache clear the processor's preprocess cache, which only the base constructor builds:
    upstream's wrapper never runs it, the patched one hands back the selected processor, built."""
    stock_cls, _ = _llava_processor_class(LLAVA_PROCESSOR)
    assert not hasattr(_construct(stock_cls), "mm_preprocess_cache"), "premise: the stock wrapper has no cache"

    patched = _patched(LLAVA_PROCESSOR, patches._LLAVA_PROCESSOR_FILE)
    processor_cls, selected_cls = _llava_processor_class(patched)
    processor = _construct(processor_cls)
    assert type(processor) is selected_cls and processor.mm_preprocess_cache == {}
    assert processor_cls.models == stock_cls.models
    _verify(patched, patches._LLAVA_PROCESSOR_FILE)


def test_the_llava_edits_refuse_the_unpatched_and_a_reworded_file():
    with pytest.raises(SystemExit, match="Llava processor lookup: the post-image is not in place"):
        _verify(LLAVA_PROCESSOR, patches._LLAVA_PROCESSOR_FILE)
    lookup_only = next(e for e in patches.EDITS if e.path == patches._LLAVA_PROCESSOR_FILE).apply(LLAVA_PROCESSOR)
    with pytest.raises(SystemExit, match="Llava selected processor: the post-image is not in place"):
        _verify(lookup_only, patches._LLAVA_PROCESSOR_FILE)
    reworded = LLAVA_PROCESSOR.replace("self.inner = self._get_sgl_processor_cls", "self.inner = self.lookup")
    with pytest.raises(SystemExit):
        _patched(reworded, patches._LLAVA_PROCESSOR_FILE)
    with pytest.raises(SystemExit):
        _patched(_patched(LLAVA_PROCESSOR, patches._LLAVA_PROCESSOR_FILE), patches._LLAVA_PROCESSOR_FILE)


class _ReadConfig:
    """Stands in for transformers' ``PretrainedConfig``: the dict a read returns, and the dict each build is handed."""

    read: dict = {}
    built: list = []

    @classmethod
    def get_config_dict(cls, *args, **kwargs):
        return copy.deepcopy(cls.read), {}

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        cls.built.append(config_dict)
        return cls


def _qwen4_config_module(read: dict) -> dict:
    """The patched config module over stand-ins, its config reads returning ``read``: ``Qwen4ExpConfig`` and the
    ``Qwen4MoeConfig`` alias, with the sub-config types the pin declares."""
    _ReadConfig.read, _ReadConfig.built = read, []
    names = {
        "PretrainedConfig": _ReadConfig,
        "Qwen4ExpVisionConfig": types.SimpleNamespace(model_type="qwen4_exp"),
        "Qwen4ExpTextConfig": types.SimpleNamespace(model_type="qwen4_exp_text"),
    }
    source = _patched(QWEN4_EXP_CONFIG, patches._QWEN4_EXP_CONFIG_FILE)
    exec(compile(source, patches._QWEN4_EXP_CONFIG_FILE, "exec"), names)  # noqa: S102 - the patched pin over stand-ins
    return names


def _flash_next_spelling(release: dict) -> dict:
    """What the release reads as on Flash-Next's classes: every type and the architecture renamed, nothing else."""
    return {
        **release,
        "model_type": "qwen4_exp",
        "source_model_type": "qwen4_moe",
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "text_config": {**release["text_config"], "model_type": "qwen4_exp_text"},
        "vision_config": {**release["vision_config"], "model_type": "qwen4_exp"},
    }


def test_both_reads_of_the_qwen4_release_build_flash_nexts_config_and_keep_its_own_values():
    """AutoConfig builds through the alias and get_config's re-read through Qwen4ExpConfig itself: each must hand
    Flash-Next's class the release under Flash-Next's types and architecture, every value as released, the input
    unchanged."""
    release = load_qwen4_release_record()["config"]
    assert release["model_type"] == "qwen4_moe" and release["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    unchanged = copy.deepcopy(release)
    module = _qwen4_config_module(release)
    module["Qwen4MoeConfig"].from_dict(release)
    assert _ReadConfig.built == [_flash_next_spelling(release)]
    assert release == unchanged
    read, _ = module["Qwen4ExpConfig"].get_config_dict("release-directory")
    assert read == _flash_next_spelling(release)
    assert module["Qwen4MoeConfig"].model_type == "qwen4_moe"


def test_a_flash_next_config_reads_as_it_did():
    flash_next = _flash_next_spelling(load_qwen4_release_record()["config"])
    del flash_next["source_model_type"]
    module = _qwen4_config_module(flash_next)
    assert module["normalize_qwen4_moe_config"](flash_next) is flash_next
    assert module["Qwen4ExpConfig"].get_config_dict("flash-next-directory")[0] == flash_next


def test_the_qwen4_config_edits_refuse_the_unpatched_files_and_a_second_run():
    config = _patched(QWEN4_EXP_CONFIG, patches._QWEN4_EXP_CONFIG_FILE)
    _verify(config, patches._QWEN4_EXP_CONFIG_FILE)
    registry = _patched(CONFIG_REGISTRY, patches._CONFIG_REGISTRY_FILE)
    assert "from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig\n" in registry
    registration = registry.index("AutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)")
    assert registration > registry.index("for name, cls in _CONFIG_REGISTRY.items():")
    _verify(registry, patches._CONFIG_REGISTRY_FILE)
    with pytest.raises(SystemExit, match="Qwen4ExpConfig reads a qwen4_moe config: the post-image is not in place"):
        _verify(QWEN4_EXP_CONFIG, patches._QWEN4_EXP_CONFIG_FILE)
    with pytest.raises(SystemExit, match="Qwen4MoeConfig import: the post-image is not in place"):
        _verify(CONFIG_REGISTRY, patches._CONFIG_REGISTRY_FILE)


def _keeps_special_tokens(source: str, *, model_type: str, source_model_type: str | None) -> bool:
    """Whether a chat request keeps special tokens, run over the serving lines with stand-ins for the server."""
    hf_config = types.SimpleNamespace(model_type=model_type)
    if source_model_type is not None:
        hf_config.source_model_type = source_model_type
    serving = types.SimpleNamespace(
        tokenizer_manager=types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=hf_config)),
        is_gpt_oss=False,
    )
    request = types.SimpleNamespace(skip_special_tokens=True)
    names = {}
    body = "def run(self, request):\n" + textwrap.indent(textwrap.dedent(source), "    ")
    exec(compile(body, patches._SERVING_CHAT_FILE, "exec"), names)  # noqa: S102 - the pinned lines over stand-ins
    names["run"](serving, request)
    return not request.skip_special_tokens


def test_the_qwen4_release_keeps_its_special_markers_and_no_other_model_changes():
    """The release's tokenizer marks </think> and <tool_call> special, so a decode that skips them leaves its parsers
    nothing to split on; Flash-Next, whose markers are plain tokens, keeps upstream's behavior."""
    patched = _patched(SERVING_CHAT, patches._SERVING_CHAT_FILE)
    assert _keeps_special_tokens(patched, model_type="qwen4_exp", source_model_type="qwen4_moe")
    assert not _keeps_special_tokens(patched, model_type="qwen4_exp", source_model_type=None)
    assert not _keeps_special_tokens(SERVING_CHAT, model_type="qwen4_exp", source_model_type="qwen4_moe")
    assert _keeps_special_tokens(patched, model_type="gemma4", source_model_type=None)
    _verify(patched, patches._SERVING_CHAT_FILE)
    with pytest.raises(SystemExit, match="Qwen4 release flag: the post-image is not in place"):
        _verify(SERVING_CHAT, patches._SERVING_CHAT_FILE)
    with pytest.raises(SystemExit, match="Qwen4 keeps its special markers: expected the pre-image exactly once"):
        _patched(patched, patches._SERVING_CHAT_FILE)


@pytest.mark.parametrize(
    "check", sorted(path.name for path in (REPO_ROOT / "docker/sglang/patches").glob("verify_*.py"))
)
def test_the_image_build_runs_each_patch_check_after_the_patch(check):
    """A check the build never runs gates nothing, and one run before the patch reads upstream's source."""
    dockerfile = (REPO_ROOT / "Dockerfile.sglang").read_text(encoding="utf-8")
    run = f"COPY docker/sglang/patches/{check} /tmp/{check}\nRUN python3 /tmp/{check} && rm /tmp/{check}\n"
    assert run in dockerfile, f"Dockerfile.sglang does not run {check}"
    assert dockerfile.index(run) > dockerfile.index("RUN python3 /opt/halo/patch_sglang.py\n"), check


def test_verify_refuses_a_gate_whose_weight_is_in_the_default_dtype():
    """A gate reading its weight live but not holding it in fp32: ``F.linear`` would mix dtypes."""
    default_dtype = GLM_GATE.replace(patches._GLM_WEIGHT_AFTER, _GLM_WEIGHT_DEFAULT_DTYPE)
    with pytest.raises(SystemExit, match="hold its weight in fp32"):
        patches.verify_glm_gate(default_dtype, "glm4_moe_lite.py")


def test_the_build_fails_once_the_gemma4_loader_is_no_longer_imported(tmp_path):
    (tmp_path / "srt/models").mkdir(parents=True)
    for name in patches._GLM_GATE_FILES:
        (tmp_path / name).write_text(GLM_GATE)
    gemma4 = tmp_path / patches._GEMMA4_ROUTER_FILE
    gemma4.write_text(_patched(GEMMA4_ROUTER, patches._GEMMA4_ROUTER_FILE))
    patches.verify_upstream(tmp_path)
    gemma4.write_text(gemma4.read_text().replace("import default_weight_loader", "import maybe_remap_kv_scale_name"))
    with pytest.raises(SystemExit, match="default_weight_loader is no longer imported"):
        patches.verify_upstream(tmp_path)


def test_verify_refuses_the_unpatched_files():
    with pytest.raises(SystemExit, match="still caches"):
        patches.verify_glm_gate(GLM_GATE_CACHING, "glm4_moe.py")
    with pytest.raises(SystemExit, match="Gemma4 router scale: the post-image is not in place"):
        _verify(GEMMA4_ROUTER, patches._GEMMA4_ROUTER_FILE)
    with pytest.raises(SystemExit, match="prefill result skip: the post-image is not in place"):
        _verify(BATCH_RESULT, patches._BATCH_RESULT_FILE)
    with pytest.raises(SystemExit, match="glm47 full-assistant grammar: the post-image is not in place"):
        _verify(FUNCTION_CALL_PARSER_INIT, patches._FUNCTION_CALL_PARSER_FILE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
