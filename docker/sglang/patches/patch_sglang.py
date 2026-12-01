"""Source edits to the installed SGLang, applied at image build through ``engine_source_patch``.

python3 patch_sglang.py            # patch the installed sglang in place
python3 patch_sglang.py --verify   # assert the post-images only
"""

import ast
import pathlib

from engine_source_patch import Edit, main

_GLM_GATE_FILES = ("srt/models/glm4_moe.py", "srt/models/glm4_moe_lite.py")
_GEMMA4_ROUTER_FILE = "srt/models/gemma4_causal.py"
_PREFILL_RESULT_FILE = "srt/managers/scheduler_components/batch_result_processor.py"
_FUNCTION_CALL_PARSER_FILE = "srt/function_call/function_call_parser.py"
_SERVER_INFO_FILE = "srt/utils/common.py"
_HYPERCONNECTION_FILE = "srt/layers/hyperconnection.py"
_LORA_CONTROL_FILE = "srt/managers/tokenizer_control_mixin.py"
_LLAVA_PROCESSOR_FILE = "srt/multimodal/processors/llava.py"

# Reported on /server_info as ``halo_patches``; the trainer matches a family's required name against it.
PATCH_NAMES = (
    "gemma4_router_scale",
    "prefill_result_skip",
    "glm47_full_assistant_grammar",
    "hyperconnection_mix_up",
    "lora_unload_forgets_name",
    "llava_selected_processor",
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
    Edit(_PREFILL_RESULT_FILE, _PREFILL_SKIP_BEFORE, _PREFILL_SKIP_AFTER, "prefill result skip"),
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
