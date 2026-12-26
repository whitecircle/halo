"""Source edits to the installed SGLang, applied at image build through ``engine_source_patch``.

python3 patch_sglang.py            # patch the installed sglang in place
python3 patch_sglang.py --verify   # assert the post-images only
"""

import ast
import pathlib

from engine_source_patch import Edit, main

_GLM_GATE_FILES = ("srt/models/glm4_moe.py", "srt/models/glm4_moe_lite.py")
_GEMMA4_ROUTER_FILE = "srt/models/gemma4_causal.py"
_BATCH_RESULT_FILE = "srt/managers/scheduler_components/batch_result_processor.py"
_FUNCTION_CALL_PARSER_FILE = "srt/function_call/function_call_parser.py"
_SERVER_INFO_FILE = "srt/utils/common.py"
_HYPERCONNECTION_FILE = "srt/layers/hyperconnection.py"
_LORA_CONTROL_FILE = "srt/managers/tokenizer_control_mixin.py"
_LLAVA_PROCESSOR_FILE = "srt/multimodal/processors/llava.py"
_QWEN4_EXP_CONFIG_FILE = "srt/configs/qwen4_exp.py"
_CONFIG_REGISTRY_FILE = "srt/utils/hf_transformers/common.py"
_SERVING_CHAT_FILE = "srt/entrypoints/openai/serving_chat.py"

# Reported on /server_info as ``halo_patches``; the trainer matches a family's required names against it.
PATCH_NAMES = (
    "gemma4_router_scale",
    "prefill_result_skip",
    "glm47_full_assistant_grammar",
    "hyperconnection_mix_up",
    "lora_unload_forgets_name",
    "llava_selected_processor",
    "qwen4_moe_release",
    "decode_checkpoint_slot",
)

_GLM_WEIGHT_AFTER = """        self.weight = nn.Parameter(
            torch.empty(
                (config.n_routed_experts, config.hidden_size), dtype=torch.float32
            )
        )
"""
_GLM_FORWARD_AFTER = """        logits = F.linear(hidden_states.to(torch.float32), self.weight, None)
"""

_GEMMA4_SCALE_BEFORE = """        self.scale = nn.Parameter(torch.ones(self.hidden_size))
"""
_GEMMA4_FUSE_BEFORE = """    def fuse_scale(self):
"""

_PREFILL_SKIP_BEFORE = """                if (
                    req.finished() and req.inflight_middle_chunks <= 0
                ) or req.is_retracted:
                    # Decode req in a mixed batch, or a retracted req. Keep an
                    # aborted middle chunk in the chunked branch long enough to
                    # drain its accounting without streaming it.
                    continue
"""
_PREFILL_SKIP_AFTER = """                if (
                    req.finished() and req.inflight_middle_chunks <= 0
                ) or req.is_retracted:
                    # The flat input-logprob array carries a block for every
                    # request in the batch, including this one, so step over it
                    # or every later request reads a shifted slice.
                    if batch.return_logprob:
                        assert extend_input_len_per_req is not None
                        assert extend_logprob_start_len_per_req is not None
                        logprob_pt += (
                            self.logprob_result_processor.calculate_num_input_logprobs(
                                req,
                                extend_input_len_per_req[i],
                                extend_logprob_start_len_per_req[i],
                            )
                        )
                    # Decode req in a mixed batch, or a retracted req. Keep an
                    # aborted middle chunk in the chunked branch long enough to
                    # drain its accounting without streaming it.
                    continue
"""

_CHECKPOINT_PUBLISH_BEFORE = """            if completed_mamba_boundary and not lazy:
                req.kv.mamba_last_track_idx = batch.mamba_track_buffer_indices[i]
                # The slot that stops being the latest still holds its
                # checkpoint; name it so a short key can fall back to it.
                req.kv.mamba_prev_track_seqlen = req.kv.mamba_last_track_seqlen
                req.kv.mamba_last_track_seqlen = req.kv.kv_committed_len - lookahead
            elif (
"""
_CHECKPOINT_PUBLISH_AFTER = """            if (
"""
_CHECKPOINT_ROTATE_BEFORE = """        should_update = completed_mamba_boundary if lazy else known_mamba_boundary
        if should_update is None or should_update:
            self._mamba_prefix_cache_update(
                req,
                batch,
                result,
                i,
                known_boundary=not lazy and known_mamba_boundary is True,
            )
"""
_CHECKPOINT_ROTATE_AFTER = """        # A boundary is published, and the slot rotated, by the result of the launch
        # that wrote it.
        if completed_mamba_boundary is None or completed_mamba_boundary:
            self._mamba_prefix_cache_update(req, batch, result, i)
"""

_GLM47_FULL_ASSISTANT_BEFORE = """        if isinstance(detector, Glm47MoeDetector):
            detector.use_full_assistant_constraint = not any(
                tool.function.strict for tool in tools
            )
"""

_SERVER_INFO_BEFORE = """    result["launch_command"] = server_args.launch_command
"""

_MIX_UP_PADDED_BEFORE = """            self._mix_up_weight_padded = None
"""
_MIX_UP_PADDED_AFTER = """            self._mix_up_weight_padded = None
            self.input_mix_weight_up.weight.weight_loader = self._load_mix_up_weight
"""
_MIX_BEFORE = """        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

"""
_MIX_LOADER = """    def _load_mix_up_weight(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)
        # The small-batch kernel reads a padded, permuted copy built at its first use and never rebuilt:
        # rewrite it in place, or an update never reaches it.
        if self._mix_up_weight_padded is not None:
            from sglang.kernels.ops.elementwise.hc_mix import permute_pad_up_weight

            self._mix_up_weight_padded.copy_(permute_pad_up_weight(param, self.hc_count))

"""

_LLAVA_CLASSMETHOD_BEFORE = """    def _get_sgl_processor_cls(self, model_type: str):
"""
_LLAVA_CLASSMETHOD_AFTER = """    @staticmethod
    def _get_sgl_processor_cls(model_type: str):
"""
_LLAVA_WRAPPER_BEFORE = """    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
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
_LLAVA_WRAPPER_AFTER = """    def __new__(cls, hf_config, server_args, _processor, *args, **kwargs):
        assert hasattr(hf_config, "vision_config")
        assert hasattr(hf_config, "text_config")

        if vision_type := getattr(hf_config.vision_config, "model_type"):
            return cls._get_sgl_processor_cls(vision_type)(
                hf_config, server_args, _processor, *args, **kwargs
            )
        else:
            raise ValueError(
                f"Required `vision_config.model_type` is not found in hf_config: `{hf_config}`"
            )
"""

_QWEN4_EXP_CONFIG_HEAD = """class Qwen4ExpConfig(PretrainedConfig):
    model_type = "qwen4_exp"
    sub_configs = {
        "vision_config": Qwen4ExpVisionConfig,
        "text_config": Qwen4ExpTextConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]
"""
_QWEN4_EXP_CONFIG_READ = """
    @classmethod
    def get_config_dict(cls, *args, **kwargs):
        config_dict, unused_kwargs = super().get_config_dict(*args, **kwargs)
        return normalize_qwen4_moe_config(config_dict), unused_kwargs
"""
_QWEN4_EXP_CONFIG_TAIL = """        super().__init__(**kwargs, tie_word_embeddings=tie_word_embeddings)
"""
_QWEN4_MOE_CONFIG = '''

def normalize_qwen4_moe_config(config_dict: dict) -> dict:
    """A ``qwen4_moe`` config under Flash-Next's types and architecture, ``source_model_type`` naming the release; any
    other config as it is."""
    if config_dict.get("model_type") != Qwen4MoeConfig.model_type:
        return config_dict
    normalized = {
        **config_dict,
        "model_type": Qwen4ExpConfig.model_type,
        "source_model_type": Qwen4MoeConfig.model_type,
        "architectures": [
            name.replace("Qwen4Moe", "Qwen4Exp", 1)
            for name in config_dict.get("architectures") or ()
        ],
    }
    for key, sub_config in Qwen4ExpConfig.sub_configs.items():
        if isinstance(normalized.get(key), dict):
            normalized[key] = {**normalized[key], "model_type": sub_config.model_type}
    return normalized


class Qwen4MoeConfig(PretrainedConfig):
    """The ``qwen4_moe`` spelling AutoConfig resolves: it builds a Qwen4ExpConfig."""

    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpConfig.from_dict(normalize_qwen4_moe_config(config_dict), **kwargs)
'''
_INTERNVL_IMPORT_BEFORE = """from sglang.srt.configs.internvl import InternVLChatConfig
"""
_REGISTER_LOOP_BEFORE = """for name, cls in _CONFIG_REGISTRY.items():
    try:
        AutoConfig.register(name, cls)
    except ValueError as e:
        err = str(e).lower()
        if "already registered" not in err and "already used" not in err:
            logger.warning("Failed to register config %s: %s", name, e)
"""
_GEMMA4_FLAG_BEFORE = """        self.is_gemma4 = (
            hasattr(self.tokenizer_manager.model_config, "hf_config")
            and hasattr(self.tokenizer_manager.model_config.hf_config, "model_type")
            and self.tokenizer_manager.model_config.hf_config.model_type
            in ("gemma4", "gemma4_unified")
        )
"""
_QWEN4_FLAG = """        self.is_qwen4_moe_release = (
            getattr(
                getattr(self.tokenizer_manager.model_config, "hf_config", None),
                "source_model_type",
                None,
            )
            == "qwen4_moe"
        )
"""
_KEEP_SPECIAL_BEFORE = """        if self.is_gpt_oss or self.is_gemma4:
            request.skip_special_tokens = False
"""
_KEEP_SPECIAL_AFTER = """        if self.is_gpt_oss or self.is_gemma4 or self.is_qwen4_moe_release:
            request.skip_special_tokens = False
"""

_LORA_UNLOAD_BEFORE = """            async with self.lora_update_lock:
                return await self._unload_lora_adapter_locked(obj)
"""
_LORA_UNLOAD_AFTER = """            async with self.lora_update_lock:
                result = await self._unload_lora_adapter_locked(obj)
                if result.success:
                    self.lora_ref_cache.pop(obj.lora_name, None)
                return result
"""

EDITS = (
    # /update_weights_from_distributed ends in model.load_weights, but the Gemma 4 router folds
    # ``scale`` into its norm weight once, behind a latch: a pushed ``scale`` would never reach routing.
    # A load of ``scale`` releases the latch.
    Edit(
        _GEMMA4_ROUTER_FILE,
        _GEMMA4_SCALE_BEFORE,
        _GEMMA4_SCALE_BEFORE + "        self.scale.weight_loader = self._load_scale\n",
        "Gemma4 router scale",
    ),
    Edit(
        _GEMMA4_ROUTER_FILE,
        _GEMMA4_FUSE_BEFORE,
        """    def _load_scale(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        default_weight_loader(param, loaded_weight)
        self._scale_fused = False

"""
        + _GEMMA4_FUSE_BEFORE,
        "Gemma4 router fuse_scale",
    ),
    # The prefill result loop reads each request's input log-probs from one flat array at a running
    # offset; upstream skips a retracted or mixed-batch-finished request without stepping over its
    # block, so every later request reads a shifted slice (a port of sgl-project/sglang#36939).
    Edit(_BATCH_RESULT_FILE, _PREFILL_SKIP_BEFORE, _PREFILL_SKIP_AFTER, "prefill result skip"),
    # A decoding hybrid request alternates its recurrent state between two slots. Upstream rotates them on a guess at the
    # next launch, so a launch can overwrite the state the radix cache is about to keep. Rotate on the result of the launch
    # that wrote one, as speculative decoding does (the ordinary-decode part of sgl-project/sglang#60046). The one launch
    # overlap has in flight by then writes no slot: a state chunk, the shortest interval, is 64 tokens.
    Edit(_BATCH_RESULT_FILE, _CHECKPOINT_PUBLISH_BEFORE, _CHECKPOINT_PUBLISH_AFTER, "decode checkpoint publication"),
    Edit(_BATCH_RESULT_FILE, _CHECKPOINT_ROTATE_BEFORE, _CHECKPOINT_ROTATE_AFTER, "decode checkpoint rotation"),
    # The glm47 parser, the one that reads GLM-4.7's calls, puts a grammar over every tool-bearing request at
    # tool_choice auto. The sampler masks under it and reports the masked log-probs while the trainer scores the
    # unmasked distribution, so RL is off-policy and a malformed call can never be sampled. Off the detector's
    # flag, which every parser build re-reads, a tool_choice other than auto keeps its structural tag.
    Edit(_FUNCTION_CALL_PARSER_FILE, _GLM47_FULL_ASSISTANT_BEFORE, "", "glm47 full-assistant grammar"),
    # Qwen3.8-Flash-Next's hyper-connection GatedResidual mixes a batch of at most 24 tokens on SM100-family GPUs
    # through a padded, permuted copy of ``input_mix_weight_up`` built at first use and never rebuilt, so a pushed
    # weight never reached it. The weight's loader rewrites the copy in place.
    Edit(_HYPERCONNECTION_FILE, _MIX_UP_PADDED_BEFORE, _MIX_UP_PADDED_AFTER, "hyper-connection mix-up loader hook"),
    Edit(_HYPERCONNECTION_FILE, _MIX_BEFORE, _MIX_BEFORE + _MIX_LOADER, "hyper-connection mix-up loader"),
    # A request naming an adapter the registry lacks reloads it from the path ``lora_ref_cache`` keeps, which is how an
    # adapter evicted past --max-loaded-loras comes back. Upstream keeps an explicitly unloaded name there too, so after
    # /unload_lora_adapter answers success and /v1/models drops the card, the next request naming it loads it again from
    # its path and is served. The explicit route forgets the name; an eviction keeps it.
    Edit(_LORA_CONTROL_FILE, _LORA_UNLOAD_BEFORE, _LORA_UNLOAD_AFTER, "LoRA unload forgets the name"),
    # Llava and Mistral 3 (``mistral3``: Ministral 3, Devstral Small 2) take their image processor through a wrapper
    # that never ran the base constructor, so it holds no preprocess cache. A successful
    # /update_weights_from_distributed and /flush_cache both clear that cache, raise AttributeError and answer 500
    # once the weights have landed. Constructing the wrapper returns the processor it selects (a port of
    # sgl-project/sglang#45868).
    Edit(_LLAVA_PROCESSOR_FILE, _LLAVA_CLASSMETHOD_BEFORE, _LLAVA_CLASSMETHOD_AFTER, "Llava processor lookup"),
    Edit(_LLAVA_PROCESSOR_FILE, _LLAVA_WRAPPER_BEFORE, _LLAVA_WRAPPER_AFTER, "Llava selected processor"),
    # Qwen4-35B-A3B (qwen4_moe) is Flash-Next's model under the names transformers 5.26 renames its classes to, which
    # 0.5.22 neither parses (its transformers 5.19 has no qwen4_moe) nor resolves. Its config loads as Flash-Next's, so
    # every architecture check and the mix-up loader above reach it unchanged (the config alias of
    # sgl-project/sglang#55182, without that PR's FP4 rounding of K and V, which the trainer does not apply).
    # get_config re-reads a registered type's config.json through its own class, so that read normalizes too.
    Edit(
        _QWEN4_EXP_CONFIG_FILE,
        _QWEN4_EXP_CONFIG_HEAD,
        _QWEN4_EXP_CONFIG_HEAD + _QWEN4_EXP_CONFIG_READ,
        "Qwen4ExpConfig reads a qwen4_moe config",
    ),
    Edit(_QWEN4_EXP_CONFIG_FILE, _QWEN4_EXP_CONFIG_TAIL, _QWEN4_EXP_CONFIG_TAIL + _QWEN4_MOE_CONFIG, "Qwen4MoeConfig"),
    Edit(
        _CONFIG_REGISTRY_FILE,
        _INTERNVL_IMPORT_BEFORE,
        _INTERNVL_IMPORT_BEFORE + "from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig\n",
        "Qwen4MoeConfig import",
    ),
    Edit(
        _CONFIG_REGISTRY_FILE,
        _REGISTER_LOOP_BEFORE,
        _REGISTER_LOOP_BEFORE + "\nAutoConfig.register(Qwen4MoeConfig.model_type, Qwen4MoeConfig)\n",
        "Qwen4MoeConfig registration",
    ),
    # The release's tokenizer marks <think>, </think>, <tool_call> and </tool_call> special, where Flash-Next's does
    # not. Upstream keeps special tokens only on a tool-bearing request, so on any other the reasoning parser never sees
    # the end of the reasoning and serves the whole turn as reasoning.
    Edit(_SERVING_CHAT_FILE, _GEMMA4_FLAG_BEFORE, _GEMMA4_FLAG_BEFORE + _QWEN4_FLAG, "Qwen4 release flag"),
    Edit(_SERVING_CHAT_FILE, _KEEP_SPECIAL_BEFORE, _KEEP_SPECIAL_AFTER, "Qwen4 keeps its special markers"),
    # Names this image and its patches on /server_info: upstream 0.5.22 takes the same routes, and the trainer
    # refuses it, since it has none of the edits above.
    Edit(
        _SERVER_INFO_FILE,
        _SERVER_INFO_BEFORE,
        _SERVER_INFO_BEFORE + f'    result["halo_patches"] = {list(PATCH_NAMES)!r}\n',
        "server_info image identity",
    ),
)


def verify_glm_gate(text: str, path: str) -> None:
    """The GLM-4 gate holds its weight in fp32 and reads it live, so a synced gate weight reaches routing."""
    if "_weight_fp32" in text:
        raise SystemExit(f"{path}: the GLM gate still caches its fp32 weight")
    if _GLM_WEIGHT_AFTER not in text or _GLM_FORWARD_AFTER not in text:
        raise SystemExit(f"{path}: the GLM gate does not hold its weight in fp32 and read it live")


def verify_upstream(root: pathlib.Path) -> None:
    """Assert the upstream code the edits rely on: the GLM-4 gates and the loader ``_load_scale`` calls."""
    for name in _GLM_GATE_FILES:
        verify_glm_gate((root / name).read_text(encoding="utf-8"), name)
    gemma4 = ast.parse((root / _GEMMA4_ROUTER_FILE).read_text(encoding="utf-8"))
    imported = {
        alias.asname or alias.name
        for node in ast.walk(gemma4)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    if "default_weight_loader" not in imported:
        raise SystemExit("Gemma4 router loader: default_weight_loader is no longer imported — upstream changed")


if __name__ == "__main__":
    main("sglang", EDITS, verify_upstream)
