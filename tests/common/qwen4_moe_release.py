"""Qwen4's tiny release (``qwen4_moe``) as stock transformers 5.26.0 lays it out and computes it: the composite's config,
the release's checkpoint layout, seeded weights any transformers regenerates, and stock's outputs on fixed rows, with
each exact tie at a QSA cutoff. Imports no ``halo``, so the writer runs where transformers defines ``qwen4_moe``:
``python -m tests.common.qwen4_moe_release --write --release <Qwen/Qwen4-35B-A3B snapshot directory>``."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import re
import tempfile
import zlib
from pathlib import Path

import torch
import transformers
from safetensors import safe_open
from safetensors.torch import save_file

RECORD_PATH = Path(__file__).with_suffix(".json")
RELEASE_REPO = "Qwen/Qwen4-35B-A3B"
SEED = 1204
# Each row reaches a query count where the indexer's 16-token budget, 4 blocks of 4, leaves most blocks out.
ROW_LENGTH = 80
PADDED_LENGTHS = (80, 53)
# The packed row's documents, each run alone by stock; the short one never reaches the budget.
DOCUMENT_LENGTHS = (36, 7, 37)
PAD_TOKEN_ID = 0
# Every unit of each projection's direction is drawn from its own seed, so the tests regenerate it.
PROJECTIONS = 4
GRAD_PROJECTIONS = 2
# The tied row's first tie comes after this many queries, the first sparse ones among them.
TIED_FROM = 28
# What a stock init leaves constant (a zero-centred norm, the PLE conv, a zero bias) is drawn at this spread, so a
# difference in the path it feeds shows.
CONSTANT_INIT_SPREAD = 0.3
TABLE_FILE = "model-00001-of-00003.safetensors"
TOWER_FILE = "model-00002-of-00003.safetensors"
MTP_FILE = "model-00003-of-00003.safetensors"
# The released text config's size fields, shrunk; every other field stays as released.
TEXT_SIZES = {
    "vocab_size": 512,
    "hidden_size": 64,
    "num_hidden_layers": 8,
    "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "hc_lowrank": 16,
    "ple_embed_dim": 64,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 997,
    "make_ngram_vocab_size_divisible_by": 64,
    "split_ngram_parts": 4,
    "indexer_head_dim": 32,
    "indexer_budget": 16,
    "max_position_embeddings": 4096,
    "bos_token_id": 1,
    "eos_token_id": 1,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [3, 3, 2],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
}
VISION_SIZES = {
    "depth": 2,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_heads": 4,
    "num_position_embeddings": 64,
    "out_hidden_size": TEXT_SIZES["hidden_size"],
}
EOS_TOKEN_ID = TEXT_SIZES["eos_token_id"]
_INDEX_FILE = "model.safetensors.index.json"
_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}
# Layer, block, expert and shard numbers, which differ between the tiny release and the real one.
_NUMBERED = re.compile(r"\.(layers\.|blocks\.|experts\.|shard_)\d+")


@functools.cache
def load_record() -> dict:
    """The record, parsed once per process; read it, never change it."""
    return json.loads(RECORD_PATH.read_text(encoding="utf-8"))


def key_pattern(key: str) -> str:
    """``key`` with its layer, block, expert and shard numbers replaced by ``N``."""
    return _NUMBERED.sub(r".\1N", key)


def _draw(key: str, spec: dict) -> torch.Tensor:
    if "values" in spec:
        return torch.tensor(spec["values"], dtype=_DTYPES[spec["dtype"]]).reshape(spec["shape"])
    generator = torch.Generator().manual_seed(SEED * 1_000_003 + zlib.crc32(key.encode()))
    values = spec["mean"] + spec["std"] * torch.randn(spec["shape"], generator=generator)
    return values.to(_DTYPES[spec["dtype"]])


def release_tensors(record: dict | None = None) -> dict[str, torch.Tensor]:
    """Every tensor of the tiny release, by checkpoint key."""
    record = record or load_record()
    return {key: _draw(key, spec) for key, spec in record["tensors"].items()}


def tensors_digest(tensors: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(tensors):
        digest.update(key.encode())
        digest.update(tensors[key].contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def write_release_checkpoint(directory: Path, record: dict | None = None) -> Path:
    """The tiny release in ``directory``: the released ``config.json`` at the tiny sizes and its tensors in the
    release's layout."""
    record = record or load_record()
    directory.mkdir(parents=True, exist_ok=True)
    tensors = release_tensors(record)
    (directory / "config.json").write_text(json.dumps(record["config"], indent=2) + "\n", encoding="utf-8")
    weight_map = {key: spec["file"] for key, spec in record["tensors"].items()}
    for name in sorted(set(weight_map.values())):
        save_file(
            {key: tensors[key] for key, file in weight_map.items() if file == name},
            directory / name,
            metadata={"format": "pt"},
        )
    total = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (directory / _INDEX_FILE).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return directory


def unit_direction(name: str, shape: torch.Size | tuple[int, ...], index: int) -> torch.Tensor:
    """A unit-norm fp64 direction over ``shape``, drawn from ``name`` and ``index`` alone."""
    generator = torch.Generator().manual_seed(SEED + 7 * index + zlib.crc32(name.encode()))
    direction = torch.randn(tuple(shape), generator=generator, dtype=torch.float64)
    return direction / direction.norm()


def logits_projections(logits: torch.Tensor) -> torch.Tensor:
    """``[..., PROJECTIONS]``: each position's logits on fixed unit directions over the vocabulary, in fp64."""
    vocab = logits.shape[-1]
    directions = torch.stack([unit_direction("logits", (vocab,), index) for index in range(PROJECTIONS)], dim=-1)
    return logits.double() @ directions


def label_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """``[batch, length - 1]`` fp64 log-probability of each next token."""
    logprobs = torch.log_softmax(logits[:, :-1].double(), dim=-1)
    return logprobs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def grad_summary(name: str, grad: torch.Tensor) -> list[float]:
    """The gradient's norm and its projections on :func:`unit_direction`, in fp64."""
    grad = grad.double()
    return [
        grad.norm().item(),
        *(
            float(grad.flatten() @ unit_direction(name, grad.shape, index).flatten())
            for index in range(GRAD_PROJECTIONS)
        ),
    ]


def key_mask_hex(row: torch.Tensor) -> str:
    """A ``[keys]`` bool row as the hex of its bit mask, key ``i`` at bit ``i``."""
    return format(sum(1 << index for index in row.nonzero().flatten().tolist()), "x")


def labels_before(input_ids: torch.Tensor, attention_mask: torch.Tensor | None, first_ties: list) -> torch.Tensor:
    """The row's labels, ignored on padding and on every token predicted at or after its row's first tied query."""
    labels = input_ids.clone()
    if attention_mask is not None:
        labels = labels.masked_fill(attention_mask == 0, -100)
    for row, query in enumerate(first_ties):
        if query is not None:
            labels[row, query + 1 :] = -100
    return labels


def _sig(value: float) -> float:
    return float(f"{value:.9g}")


def _tiny_config_dict(released: dict) -> dict:
    root = {k: v for k, v in released.items() if k not in ("text_config", "vision_config")}
    return {
        **root,
        "text_config": {**released["text_config"], **TEXT_SIZES},
        "vision_config": {**released["vision_config"], **VISION_SIZES},
    }


def _safetensors_index(directory: Path) -> dict[str, tuple[str, list[int]]]:
    """``{key: (dtype, shape)}`` from the headers of every file the directory's index names."""
    index = directory / _INDEX_FILE
    files = (
        sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    )
    out = {}
    for name in files:
        with safe_open(directory / name, "pt") as handle:
            for key in handle.keys():  # noqa: SIM118 - safe_open has .keys() but is not a mapping
                part = handle.get_slice(key)
                out[key] = (part.get_dtype(), list(part.get_shape()))
    return out


def _mtp_shapes(text_config: dict, shapes: dict[str, list[int]], released_mtp: list[str]) -> dict:
    """The release's ``mtp.*`` names at the tiny sizes: a decoder layer's tensors as the first attention layer's,
    the mixer as the tower's, and the two input projections and norms from the hidden width."""
    hidden, streams = text_config["hidden_size"], text_config["hc_count"]
    layer = next(index for index, kind in enumerate(text_config["layer_types"]) if kind != "linear_attention")
    own = {
        "mtp.fc_embedding.weight": [hidden, hidden],
        "mtp.fc_hidden.weight": [hidden, hidden],
        "mtp.pre_fc_norm_embedding.weight": [hidden],
        "mtp.pre_fc_norm_hidden.weight": [streams * hidden],
    }
    for name in released_mtp:
        if name not in own:
            source = name.replace("mtp.layers.0.", f"model.language_model.layers.{layer}.").replace(
                "mtp.hyper_connection_mixer.", "model.language_model.hyper_connection_mixer."
            )
            own[name] = shapes[source]
    return own


def _init_spec(shape: list[int], tensor: torch.Tensor) -> dict:
    """The release stores every float tensor in bf16 and its integer buffers as they are."""
    if not tensor.is_floating_point():
        return {"dtype": "I64", "shape": shape, "values": tensor.flatten().tolist()}
    tensor = tensor.float()
    std = tensor.std().item() if tensor.numel() > 1 else 0.0
    return {
        "dtype": "BF16",
        "shape": shape,
        "mean": _sig(tensor.mean().item()),
        "std": _sig(std if std > 0 else CONSTANT_INIT_SPREAD),
    }


def _file(key: str) -> str:
    if ".ngram_embedding.shard_" in key:
        return TABLE_FILE
    return MTP_FILE if key.startswith("mtp.") else TOWER_FILE


def _layout(moe, config, work: Path, released_mtp: list[str]) -> dict:
    """Each tensor's draw and file: stock's own save for every key but the expert banks, which the release stores
    fused as the module holds them, and the ``mtp.*`` head beside them."""
    torch.manual_seed(SEED)
    model = moe.Qwen4MoeForConditionalGeneration(config)
    model.save_pretrained(work / "stock")
    saved = _safetensors_index(work / "stock")
    state = model.state_dict()
    tensors = {}
    with safe_open(work / "stock" / "model.safetensors", "pt") as handle:
        for key, (dtype, shape) in saved.items():
            if ".mlp.experts." in key:
                continue
            tensors[key] = _init_spec(shape, handle.get_tensor(key))
    for key, tensor in state.items():
        if key.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            tensors[key] = _init_spec(list(tensor.shape), tensor)
    shapes = {key: list(tensor.shape) for key, tensor in state.items()}
    for key, shape in _mtp_shapes(config.text_config.to_dict(), shapes, released_mtp).items():
        tensors[key] = _init_spec(shape, torch.randn(shape) * config.text_config.initializer_range)
    return {key: {"file": _file(key), **tensors[key]} for key in sorted(tensors)}


def _rows(seed: int) -> dict[str, dict]:
    generator = torch.Generator().manual_seed(seed)

    def ids(batch: int, length: int) -> torch.Tensor:
        return torch.randint(2, TEXT_SIZES["vocab_size"], (batch, length), generator=generator)

    single = ids(1, ROW_LENGTH)
    single[0, 27] = EOS_TOKEN_ID
    rows = {"single": {"input_ids": single}}
    for name, left in (("right_padded", False), ("left_padded", True)):
        batch = ids(2, ROW_LENGTH)
        batch[0, 20] = EOS_TOKEN_ID
        mask = torch.zeros(2, ROW_LENGTH, dtype=torch.long)
        for row, length in enumerate(PADDED_LENGTHS):
            start = ROW_LENGTH - length if left else 0
            mask[row, start : start + length] = 1
        batch[1, (ROW_LENGTH - PADDED_LENGTHS[1] if left else 0) + 31] = EOS_TOKEN_ID
        rows[name] = {"input_ids": batch.masked_fill(mask == 0, PAD_TOKEN_ID), "attention_mask": mask}
    for index, length in enumerate(DOCUMENT_LENGTHS):
        document = ids(1, length)
        if length > 20:
            document[0, length // 3] = EOS_TOKEN_ID
        rows[f"document_{index}"] = {"input_ids": document}
    return rows


class _StockProbe:
    """Records each indexer's key selection and each top-k call's scores while installed on stock's module."""

    def __init__(self, moe, model):
        self.moe, self.calls, self.selections = moe, [], []
        self._topk = moe.select_topk_indices
        moe.select_topk_indices = self._recording_topk
        self._handles = [
            module.register_forward_hook(self._indexer_hook, with_kwargs=True)
            for module in model.modules()
            if type(module).__name__ == "Qwen4MoeTextQSAIndexer"
        ]

    def _recording_topk(self, scores, budget, deterministic=False):
        self.calls.append((scores.detach().clone(), budget))
        return self._topk(scores, budget, deterministic)

    def _indexer_hook(self, module, args, kwargs, output):
        hidden = kwargs.get("hidden_states", args[0] if args else None)
        length = hidden.shape[1]
        indices = output.detach().long()
        valid = (indices >= 0) & (indices < length)
        keys = torch.zeros(*indices.shape[:-1], length + 1, dtype=torch.bool)
        keys.scatter_(-1, torch.where(valid, indices, length), True)
        self.selections.append(keys[..., :length])

    def clear(self):
        self.calls.clear()
        self.selections.clear()

    def remove(self):
        self.moe.select_topk_indices = self._topk
        for handle in self._handles:
            handle.remove()

    def ties(self, valid: torch.Tensor) -> list[tuple[int, int, int, torch.Tensor]]:
        """``(call, row, query, tied groups)`` wherever the k-th and next finite scores are equal."""
        found = []
        for call, (scores, budget) in enumerate(self.calls):
            if scores.dim() != 3:
                continue
            ranked = scores.sort(dim=-1, descending=True).values
            if ranked.shape[-1] <= budget:
                continue
            kth, after = ranked[..., budget - 1], ranked[..., budget]
            tied = (kth == after) & torch.isfinite(kth) & valid
            for row, query in tied.nonzero().tolist():
                found.append((call, row, query, scores[row, query] == kth[row, query]))
        return found


def _group_keys(groups: torch.Tensor, attention_mask: torch.Tensor | None, row: int, ratio: int) -> torch.Tensor:
    """The physical keys of the tied groups, counted over the row's valid tokens as stock counts them."""
    valid = (
        torch.ones(groups.shape[0] * ratio, dtype=torch.bool) if attention_mask is None else attention_mask[row].bool()
    )
    physical = valid.nonzero().flatten()
    keys = torch.zeros(valid.shape[0], dtype=torch.bool)
    for group in groups.nonzero().flatten().tolist():
        ranks = torch.arange(group * ratio, (group + 1) * ratio)
        keys[physical[ranks[ranks < physical.numel()]]] = True
    return keys


def _first_ties(probe: _StockProbe, row: dict, ratio: int) -> tuple[list, list]:
    ids, mask = row["input_ids"], row.get("attention_mask")
    valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
    ties = probe.ties(valid)
    first = [None] * ids.shape[0]
    for _, batch_row, query, _ in ties:
        first[batch_row] = query if first[batch_row] is None else min(first[batch_row], query)
    recorded = [
        {
            "call": call,
            "row": batch_row,
            "query": query,
            "keys": key_mask_hex(_group_keys(groups, mask, batch_row, ratio)),
        }
        for call, batch_row, query, groups in ties
    ]
    return first, recorded


def _run_row(moe, model32, model16, row: dict, ratio: int) -> dict:
    probe = _StockProbe(moe, model32)
    kwargs = dict(row)
    try:
        with torch.no_grad():
            logits = model32.eval()(**kwargs, use_cache=False).logits
        first, ties = _first_ties(probe, row, ratio)
        selections = [
            [[key_mask_hex(keys[b, q]) for q in range(keys.shape[1])] for b in range(keys.shape[0])]
            for keys in probe.selections
        ]
    finally:
        probe.remove()
    with torch.no_grad():
        logits16 = model16.eval()(**kwargs, use_cache=False).logits
    mask = row.get("attention_mask")
    labels = labels_before(row["input_ids"], mask, first)
    model32.train()
    model32.zero_grad(set_to_none=True)
    loss = model32(**kwargs, labels=labels, use_cache=False).loss
    loss.backward()
    grads = {
        name: [_sig(v) for v in grad_summary(name, parameter.grad)]
        for name, parameter in model32.named_parameters()
        if parameter.grad is not None and ".ngram_embedding." not in name
    }
    model32.zero_grad(set_to_none=True)
    model32.eval()
    nested = lambda tensor: [[_sig(v) for v in row_values] for row_values in tensor.tolist()]  # noqa: E731
    return {
        "first_tie": first,
        "ties": ties,
        "selections": selections,
        "label_logprobs": nested(label_logprobs(logits, row["input_ids"])),
        "bf16_label_logprobs": nested(label_logprobs(logits16.float(), row["input_ids"])),
        "argmax": logits.argmax(-1).tolist(),
        "projections": [[[_sig(v) for v in position] for position in b] for b in logits_projections(logits).tolist()],
        "loss": _sig(loss.item()),
        "label_count": int((labels[:, 1:] != -100).sum()),
        "grads": grads,
    }


def _earliest_ties(moe, model, rows: dict, ratio: int) -> dict[str, float]:
    probe = _StockProbe(moe, model)
    earliest = {}
    try:
        for name, row in rows.items():
            probe.clear()
            with torch.no_grad():
                model.eval()(**row, use_cache=False)
            first, _ = _first_ties(probe, row, ratio)
            earliest[name] = min((query for query in first if query is not None), default=math.inf)
    finally:
        probe.remove()
    return earliest


def _pick_rows(moe, model, ratio: int) -> tuple[int, dict]:
    """The rows of the first of 64 seeds with no exact tie at a QSA cutoff (else of the seed whose earliest tie sits
    latest), and ``tied``: the first single row tied at a query past :data:`TIED_FROM`, so the tie path runs too."""
    best, tied = None, None
    for seed in range(SEED, SEED + 64):
        rows = _rows(seed)
        earliest = _earliest_ties(moe, model, rows, ratio)
        if tied is None and TIED_FROM <= earliest["single"] < math.inf:
            tied = rows["single"]
        if best is None or min(earliest.values()) > best[0]:
            best = (min(earliest.values()), seed, rows)
        if best[0] == math.inf and tied is not None:
            break
    if tied is None:
        raise SystemExit(f"no seed ties a single row at a query past {TIED_FROM}")
    return best[1], {**best[2], "tied": tied}


def _record(release: Path) -> dict:
    # Absent from the pinned transformers by design: the record is written where a release defines qwen4_moe.
    import transformers.models.qwen4_moe.modeling_qwen4_moe as moe  # noqa: PLC0415
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: PLC0415

    torch.set_num_threads(8)
    released = json.loads((release / "config.json").read_text())
    release_keys = _safetensors_index(release)
    released_mtp = sorted(key for key in release_keys if key.startswith("mtp."))
    config = Qwen4MoeConfig.from_dict(_tiny_config_dict(released))
    config._attn_implementation = "sdpa"
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        record = {"config": _tiny_config_dict(released), "tensors": _layout(moe, config, work, released_mtp)}
        checkpoint = write_release_checkpoint(work / "release", record)
        tensors = release_tensors(record)
        patterns = sorted({f"{key_pattern(k)} {dtype}" for k, (dtype, _) in _safetensors_index(checkpoint).items()})
        release_patterns = sorted({f"{key_pattern(k)} {dtype}" for k, (dtype, _) in release_keys.items()})
        if patterns != release_patterns:
            raise SystemExit(f"layout differs from the release: {sorted(set(patterns) ^ set(release_patterns))}")
        composite, composite_info = moe.Qwen4MoeForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float32, output_loading_info=True, attn_implementation="sdpa"
        )
        model32, text_info = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.float32, output_loading_info=True, attn_implementation="sdpa"
        )
        model16 = transformers.AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        for info in (composite_info, text_info):
            if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
                raise SystemExit(f"stock does not load the tiny release cleanly: {info}")
        ratio = config.text_config.indexer_compress_ratio
        row_seed, rows = _pick_rows(moe, model32, ratio)
        outputs = {name: _run_row(moe, model32, model16, row, ratio) for name, row in rows.items()}
    parsed = Qwen4MoeConfig.from_pretrained(release).to_dict()
    return {
        "_about": (
            f"Written by stock transformers {transformers.__version__} with no Halo import. 'config' and 'tensors' "
            "are the tiny release: the released config with its size fields shrunk, stock's own save of the "
            "composite except the expert banks, stored fused as the release stores them, and the release's mtp.* "
            "names at the tiny sizes; each float tensor is drawn as mean + std * randn from its key's seed, at the "
            "spread a stock init gives it (a constant init at 0.3). 'outputs' holds stock's fp32 and bf16 forwards "
            "on 'rows': per position the next token's log-probability, the logits on fixed unit directions and the "
            "argmax; each indexed layer's key selection per query; every exact tie at a QSA group cutoff, which "
            "'tied' holds on purpose; and, in "
            "train mode with every label from the row's first tie on ignored, the loss and each parameter's "
            "gradient norm and projections."
        ),
        "transformers": transformers.__version__,
        "release": {
            "repo": RELEASE_REPO,
            "revision": release.name,
            "config": released,
            "parsed_config": parsed,
            "key_patterns": release_patterns,
        },
        **record,
        "digest": tensors_digest(tensors),
        "row_seed": row_seed,
        "rows": {name: {k: v.tolist() for k, v in row.items()} for name, row in rows.items()},
        "outputs": outputs,
    }


def _is_scalar_list(value) -> bool:
    return isinstance(value, list) and not any(isinstance(item, (dict, list)) for item in value)


def _fits_a_line(value) -> bool:
    """A scalar, a list of scalars or of such lists, or a mapping of scalars and such lists."""
    if isinstance(value, dict):
        return all(not isinstance(item, (dict, list)) or _is_scalar_list(item) for item in value.values())
    if isinstance(value, list):
        return all(not isinstance(item, (dict, list)) or _is_scalar_list(item) for item in value)
    return True


def dump_record(value, indent: int = 0) -> str:
    """JSON with one entry per line, each value that :func:`_fits_a_line` on its entry's line."""
    pad = " " * indent
    if _fits_a_line(value):
        return json.dumps(value)
    if isinstance(value, dict):
        entries = [f"{pad} {json.dumps(key)}: {dump_record(item, indent + 1)}" for key, item in value.items()]
        return "{\n" + ",\n".join(entries) + f"\n{pad}}}"
    return "[\n" + ",\n".join(f"{pad} {dump_record(item, indent + 1)}" for item in value) + f"\n{pad}]"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Re-record {RECORD_PATH.name} with a transformers defining qwen4_moe."
    )
    parser.add_argument("--write", action="store_true", help="rewrite the record")
    parser.add_argument(
        "--release", type=Path, help=f"a local snapshot of {RELEASE_REPO}, read for its config and keys"
    )
    parser.add_argument("--out", type=Path, default=RECORD_PATH, help="where to write the record")
    arguments = parser.parse_args()
    if not arguments.write or arguments.release is None:
        parser.error("pass --write and --release to re-record")
    arguments.out.write_text(dump_record(_record(arguments.release)) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
