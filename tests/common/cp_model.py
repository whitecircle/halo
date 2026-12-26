"""CP-wrapper fixtures: a wrapper without CUDA attention patching, and a probe of the output embedding's inputs."""

import contextlib
from collections.abc import Iterator

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from halo.distributed.context_parallel.config import CPConfig
from halo.distributed.context_parallel.model_rules import SUPPORTED_ATTN_IMPLEMENTATIONS
from halo.distributed.context_parallel.ulysses_model import UlyssesModel


def tiny_cp_qwen3(*, num_hidden_layers: int = 2):
    """A tiny Qwen3 that passes the CP model check and still runs on CPU."""
    config = AutoConfig.for_model(
        "qwen3",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    # Built eager (flash-attn cannot instantiate on CPU) but declaring what the CP validator reads.
    model.config._attn_implementation = SUPPORTED_ATTN_IMPLEMENTATIONS[0]
    return model


def one_rank_cp(model) -> UlyssesModel:
    """``model`` under the production CP wrapper, with one rank and no process group."""
    return UlyssesModel(model, CPConfig(1, stage_world_size=1, stage_base_rank=0, nvlink_domain_size=1))


def unpatched_cp_wrapper(model, *, cp_size=1, cp_rank=0, cp_config=None):
    """A production :class:`UlyssesModel` over ``model`` with attention unpatched, so a CPU test can supply its own
    attention or hidden states."""
    if cp_config is None:
        cp_config = CPConfig.__new__(CPConfig)
        cp_config.cp_size, cp_config.cp_rank, cp_config.process_group = cp_size, cp_rank, None
    wrapper = UlyssesModel.__new__(UlyssesModel)
    nn.Module.__init__(wrapper)
    wrapper.model = model
    wrapper.cp_config = cp_config
    return wrapper


@contextlib.contextmanager
def head_input_lengths(model: nn.Module) -> Iterator[list[int]]:
    """The sequence length of each input the output embedding projects inside the block: how many positions' logits the
    forward builds."""
    lengths: list[int] = []
    handle = model.get_output_embeddings().register_forward_hook(
        lambda _module, args, _output: lengths.append(args[0].shape[-2])
    )
    try:
        yield lengths
    finally:
        handle.remove()
