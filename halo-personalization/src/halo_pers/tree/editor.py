"""Small LoRA hypernetwork editors → PEFT AdapterPatch leaf.

Two editors share the same ``update_leaf(editor)`` export path:

- Hub ``RuleLoRAHypernetwork`` (``broadfield-dev/hypernetwork-qwen3-0.6b-r16-n180``):
  four attn module-id slots, layer-broadcast tiles (try 1). Hub layout cannot emit
  MLP gate/up/down, so MLP-complete leaves use LeafPatch instead.
- Task-trained ``LeafPatchHypernetwork``: MiniLM rule embed → per-(layer, module)
  full-shape ΔA/ΔB on attn q/k/v/o **and** MLP gate/up/down (GD/residual leaf shape),
  distilled onto residual AdapterPatch targets.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

DEFAULT_EDITOR_REPO = "broadfield-dev/hypernetwork-qwen3-0.6b-r16-n180"
DEFAULT_EDITOR_FILE = "hypernetwork_best.pt"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_HUB_TRAIN_STEPS = 64
DEFAULT_LEAF_PATCH_STEPS = 400
LEAF_PATCH_KIND = "leaf_patch"

# Matches broadfield rule_metadata.rule_type_id.
RULE_TYPE_IDS = {
    "Tone": 0,
    "Constraint": 1,
    "Safety": 2,
    "Format": 3,
    "Persona": 4,
    "Knowledge": 5,
}

# Hub hypernet tile slots (attn only; cannot emit MLP).
HUB_MODULE_IDS = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}
# LeafPatch / GD / residual AdapterPatch: attn + MLP, all decoder layers.
MODULE_IDS = {
    "q_proj": 0,
    "k_proj": 1,
    "v_proj": 2,
    "o_proj": 3,
    "gate_proj": 4,
    "up_proj": 5,
    "down_proj": 6,
}
MODULE_BLOCK = {
    "q_proj": "self_attn",
    "k_proj": "self_attn",
    "v_proj": "self_attn",
    "o_proj": "self_attn",
    "gate_proj": "mlp",
    "up_proj": "mlp",
    "down_proj": "mlp",
}

USER_RULES = {
    "u1": {
        "rule_type": "Persona",
        "weight": 0.9,
        "description": ("Prefer before-work morning workout slots when both morning and evening are free."),
    },
    "u2": {
        "rule_type": "Persona",
        "weight": 0.9,
        "description": ("Prefer after-work evening workout slots when both morning and evening are free."),
    },
}

# Short paraphrase bag for residual distill (exact string + near-synonyms).
RULE_PARAPHRASES = {
    "u1": [
        USER_RULES["u1"]["description"],
        "When morning and evening are both free, pick the morning before-work workout.",
        "Schedule workouts in the morning before work if both slots are open.",
    ],
    "u2": [
        USER_RULES["u2"]["description"],
        "When morning and evening are both free, pick the evening after-work workout.",
        "Schedule workouts in the evening after work if both slots are open.",
    ],
}

QWEN3_06B_NUM_LAYERS = 28
# q_proj out / o_proj in are 2048; k/v and q-in / o-out are 1024; MLP intermediate is 3072.
ATTN_WIDE = 2048
ATTN_HIDDEN = 1024
MLP_INTERMEDIATE = 3072

# module → (A_in_features / lora_A cols, B_out_features / lora_B rows)
MODULE_SHAPES = {
    "q_proj": (ATTN_HIDDEN, ATTN_WIDE),
    "k_proj": (ATTN_HIDDEN, ATTN_HIDDEN),
    "v_proj": (ATTN_HIDDEN, ATTN_HIDDEN),
    "o_proj": (ATTN_WIDE, ATTN_HIDDEN),
    "gate_proj": (ATTN_HIDDEN, MLP_INTERMEDIATE),
    "up_proj": (ATTN_HIDDEN, MLP_INTERMEDIATE),
    "down_proj": (MLP_INTERMEDIATE, ATTN_HIDDEN),
}


class RuleLoRAHypernetwork(nn.Module):
    """MLP hypernetwork: rule embedding → LoRA A (r×C) and B (C×r) tiles."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.rule_type_embedding = nn.Embedding(config["num_rule_types"], config["rule_type_embed_dim"])
        self.layer_id_embedding = nn.Embedding(config["num_layers"], config["layer_id_embed_dim"])
        in_dim = config["embedding_dim"] + config["rule_type_embed_dim"] + config["layer_id_embed_dim"] + 1
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
        )
        out = config["lora_rank"] * config["lora_a_cols"]
        self.head_A = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, out))
        self.head_B = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, out))

    def forward(
        self,
        embedding: torch.Tensor,
        rule_type_id: torch.Tensor,
        layer_id: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat(
            [
                embedding,
                self.rule_type_embedding(rule_type_id),
                self.layer_id_embedding(layer_id),
                weight.view(-1, 1),
            ],
            dim=-1,
        )
        h = self.trunk(x)
        rank = self.config["lora_rank"]
        cols = self.config["lora_a_cols"]
        a = self.head_A(h).view(-1, rank, cols)
        b = self.head_B(h).view(-1, cols, rank)
        return a, b


class LeafPatchHypernetwork(nn.Module):
    """Rule embed → per-(layer, module) full-shape LoRA A/B for attn+MLP (7 modules)."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = dict(config)
        self.config["kind"] = LEAF_PATCH_KIND
        self.rule_type_embedding = nn.Embedding(config["num_rule_types"], config["rule_type_embed_dim"])
        self.layer_id_embedding = nn.Embedding(config["num_layers"], config["layer_id_embed_dim"])
        self.module_id_embedding = nn.Embedding(config["num_modules"], config["module_id_embed_dim"])
        in_dim = (
            config["embedding_dim"]
            + config["rule_type_embed_dim"]
            + config["layer_id_embed_dim"]
            + config["module_id_embed_dim"]
            + 1
        )
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
        )
        rank = int(config["lora_rank"])
        self.heads_A = nn.ModuleDict()
        self.heads_B = nn.ModuleDict()
        for module, (a_cols, b_rows) in MODULE_SHAPES.items():
            self.heads_A[module] = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, rank * a_cols))
            self.heads_B[module] = nn.Sequential(nn.Linear(512, 256), nn.GELU(), nn.Linear(256, b_rows * rank))

    def encode(
        self,
        embedding: torch.Tensor,
        rule_type_id: torch.Tensor,
        layer_id: torch.Tensor,
        module_id: torch.Tensor,
        weight: torch.Tensor,
    ) -> torch.Tensor:
        return self.trunk(
            torch.cat(
                [
                    embedding,
                    self.rule_type_embedding(rule_type_id),
                    self.layer_id_embedding(layer_id),
                    self.module_id_embedding(module_id),
                    weight.view(-1, 1),
                ],
                dim=-1,
            )
        )

    def forward_module(
        self,
        embedding: torch.Tensor,
        rule_type_id: torch.Tensor,
        layer_id: torch.Tensor,
        module: str,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if module not in MODULE_IDS:
            raise ValueError(f"unsupported leaf-patch module {module!r}; expected one of {sorted(MODULE_IDS)}")
        mid = MODULE_IDS[module]
        module_id = torch.full_like(layer_id, mid)
        h = self.encode(embedding, rule_type_id, layer_id, module_id, weight)
        rank = int(self.config["lora_rank"])
        a_cols, b_rows = MODULE_SHAPES[module]
        a = self.heads_A[module](h).view(-1, rank, a_cols)
        b = self.heads_B[module](h).view(-1, b_rows, rank)
        return a, b


EditorNet = RuleLoRAHypernetwork | LeafPatchHypernetwork


def default_leaf_patch_config(*, rank: int = 8) -> dict[str, Any]:
    return {
        "kind": LEAF_PATCH_KIND,
        "embedding_dim": 384,
        "rule_type_embed_dim": 32,
        "layer_id_embed_dim": 32,
        "module_id_embed_dim": 16,
        "num_rule_types": len(RULE_TYPE_IDS),
        "num_layers": QWEN3_06B_NUM_LAYERS,
        "num_modules": len(MODULE_IDS),
        "lora_rank": int(rank),
        "lora_a_cols": ATTN_HIDDEN,
    }


def leaf_patch_examples(
    targets: dict[str, Path | str],
    *,
    users: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build residual-distill examples from per-user AdapterPatch dirs."""
    chosen = users if users is not None else tuple(targets)
    examples: list[dict[str, Any]] = []
    for user in chosen:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        if user not in targets:
            raise ValueError(f"missing target adapter for {user!r}")
        rule = USER_RULES[user]
        examples.append(
            {
                "user": user,
                "target_adapter": targets[user],
                "descriptions": list(RULE_PARAPHRASES[user]),
                "rule_type": rule["rule_type"],
                "rule_weight": float(rule["weight"]),
            }
        )
    return examples


def _editor_from_ckpt(
    ckpt: Any,
    *,
    device: str | torch.device,
    path: str | Path,
) -> EditorNet:
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError(f"editor checkpoint missing state_dict/config: {path}")
    cfg = dict(ckpt["config"])
    model: EditorNet = LeafPatchHypernetwork(cfg) if cfg.get("kind") == LEAF_PATCH_KIND else RuleLoRAHypernetwork(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def load_editor(
    *,
    repo_id: str = DEFAULT_EDITOR_REPO,
    filename: str = DEFAULT_EDITOR_FILE,
    device: str | torch.device = "cpu",
) -> RuleLoRAHypernetwork:
    """Download and load the broadfield Qwen3-0.6B LoRA hypernetwork."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download(repo_id, filename)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = _editor_from_ckpt(ckpt, device=device, path=path)
    if not isinstance(model, RuleLoRAHypernetwork):
        raise TypeError(f"Hub editor expected RuleLoRAHypernetwork, got {type(model).__name__}")
    return model


def load_editor_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> EditorNet:
    """Load a local editor checkpoint (``state_dict`` + ``config``)."""
    ckpt_path = Path(path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return _editor_from_ckpt(ckpt, device=device, path=ckpt_path)


def embed_rule_text(texts: list[str], *, model_id: str = DEFAULT_EMBED_MODEL) -> torch.Tensor:
    """Sentence embedding for rule strings (384-d MiniLM by default)."""
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    encoder = SentenceTransformer(model_id)
    return torch.tensor(encoder.encode(texts), dtype=torch.float32)


def _place_tile(
    *,
    module: str,
    a_tile: torch.Tensor,
    b_tile: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map 1024-wide Hub hypernet tiles into Qwen3-0.6B q/k/v/o LoRA shapes."""
    rank, cols = a_tile.shape
    if module in ("k_proj", "v_proj"):
        return a_tile, b_tile
    if module == "q_proj":
        b = torch.zeros(ATTN_WIDE, rank, dtype=a_tile.dtype)
        b[:cols] = b_tile
        return a_tile, b
    if module == "o_proj":
        a = torch.zeros(rank, ATTN_WIDE, dtype=a_tile.dtype)
        a[:, :cols] = a_tile
        return a, b_tile
    raise ValueError(f"unsupported Hub editor module {module!r}; Hub tiles are attn-only")


def _adapter_config(
    *,
    base_model: str,
    rank: int,
    lora_alpha: int,
    target_modules: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    return {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "target_modules": list(target_modules if target_modules is not None else MODULE_IDS),
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
    }


def _find_lora_pair(
    state: dict[str, torch.Tensor],
    *,
    layer: int,
    module: str,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    block = MODULE_BLOCK[module]
    suffixes = (
        f"layers.{layer}.{block}.{module}.lora_A.weight",
        f"layers.{layer}.{block}.{module}.lora_A.default.weight",
    )
    for a_key in state:
        if not a_key.endswith(suffixes[0]) and not a_key.endswith(suffixes[1]):
            continue
        b_key = a_key.replace("lora_A", "lora_B")
        if b_key not in state:
            continue
        return state[a_key].float(), state[b_key].float()
    return None


def extract_lora_targets(
    adapter_dir: Path | str,
    *,
    rank: int | None = None,
    num_layers: int = QWEN3_06B_NUM_LAYERS,
    modules: dict[str, int] | None = None,
) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Load per-layer A/B targets for the requested modules from a PEFT adapter dir."""
    from safetensors.torch import load_file  # noqa: PLC0415

    module_ids = modules if modules is not None else MODULE_IDS
    target = Path(adapter_dir)
    state = load_file(str(target / "adapter_model.safetensors"))
    cfg_path = target / "adapter_config.json"
    cfg_rank = None
    if cfg_path.is_file():
        cfg_rank = int(json.loads(cfg_path.read_text()).get("r") or 0) or None
    use_rank = int(rank if rank is not None else (cfg_rank or 8))

    out: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {m: {} for m in module_ids}
    for layer in range(num_layers):
        for module in module_ids:
            a_cols, b_rows = MODULE_SHAPES[module]
            pair = _find_lora_pair(state, layer=layer, module=module)
            if pair is None:
                continue
            a, b = pair
            a_pad = torch.zeros(use_rank, a_cols)
            b_pad = torch.zeros(b_rows, use_rank)
            r_use = min(use_rank, a.shape[0], b.shape[1])
            c_use = min(a_cols, a.shape[1])
            row_use = min(b_rows, b.shape[0])
            a_pad[:r_use, :c_use] = a[:r_use, :c_use]
            b_pad[:row_use, :r_use] = b[:row_use, :r_use]
            out[module][str(layer)] = (a_pad, b_pad)
    if not any(out[m] for m in out):
        raise ValueError(f"no LoRA tensors for {sorted(module_ids)} found in {target}")
    return out


def extract_attn_targets(
    adapter_dir: Path | str,
    *,
    rank: int | None = None,
    num_layers: int = QWEN3_06B_NUM_LAYERS,
) -> dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Load per-layer attn A/B targets (Hub distill path; no MLP)."""
    return extract_lora_targets(
        adapter_dir,
        rank=rank,
        num_layers=num_layers,
        modules=HUB_MODULE_IDS,
    )


def _lora_keys(layer: int, module: str) -> tuple[str, str]:
    if module not in MODULE_BLOCK:
        raise ValueError(f"unknown module {module!r}; expected one of {sorted(MODULE_BLOCK)}")
    prefix = f"base_model.model.model.layers.{layer}.{MODULE_BLOCK[module]}.{module}"
    return f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight"


def predict_lora_state(
    editor: EditorNet,
    *,
    embedding: torch.Tensor,
    rule_type: str,
    weight: float,
    num_layers: int = QWEN3_06B_NUM_LAYERS,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Predict PEFT state_dict tensors for all decoder layers × editor modules."""
    if rule_type not in RULE_TYPE_IDS:
        raise ValueError(f"unknown rule_type {rule_type!r}; expected one of {sorted(RULE_TYPE_IDS)}")
    if embedding.ndim != 1:
        embedding = embedding.reshape(-1)
    emb = embedding.to(device=device, dtype=torch.float32).unsqueeze(0)
    type_id = torch.tensor([RULE_TYPE_IDS[rule_type]], device=device)
    w = torch.tensor([float(weight)], dtype=torch.float32, device=device)
    state: dict[str, torch.Tensor] = {}
    editor.eval()
    with torch.no_grad():
        if isinstance(editor, LeafPatchHypernetwork):
            for module in MODULE_IDS:
                layer_ids = torch.arange(num_layers, device=device)
                emb_b = emb.expand(num_layers, -1)
                type_b = type_id.expand(num_layers)
                w_b = w.expand(num_layers)
                a_b, b_b = editor.forward_module(emb_b, type_b, layer_ids, module, w_b)
                for layer in range(num_layers):
                    a_key, b_key = _lora_keys(layer, module)
                    state[a_key] = a_b[layer].detach().cpu().contiguous().clone()
                    state[b_key] = b_b[layer].detach().cpu().contiguous().clone()
            return state

        tiles: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for module, mid in HUB_MODULE_IDS.items():
            a, b = editor(emb, type_id, torch.tensor([mid], device=device), w)
            tiles[module] = (a[0].cpu(), b[0].cpu())
        for layer in range(num_layers):
            for module, (a_tile, b_tile) in tiles.items():
                a, b = _place_tile(module=module, a_tile=a_tile, b_tile=b_tile)
                a_key, b_key = _lora_keys(layer, module)
                # Clone so safetensors does not see cross-layer shared storage.
                state[a_key] = a.contiguous().clone()
                state[b_key] = b.contiguous().clone()
    return state


def write_editor_adapter(
    state: dict[str, torch.Tensor],
    *,
    out_dir: Path | str,
    base_model: str = DEFAULT_BASE_MODEL,
    rank: int,
    lora_alpha: int | None = None,
    target_modules: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Write PEFT adapter_config.json + adapter_model.safetensors."""
    from safetensors.torch import save_file  # noqa: PLC0415

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    alpha = int(lora_alpha if lora_alpha is not None else 2 * rank)
    modules = list(target_modules if target_modules is not None else MODULE_IDS)
    (out / "adapter_config.json").write_text(
        json.dumps(
            _adapter_config(base_model=base_model, rank=rank, lora_alpha=alpha, target_modules=modules),
            indent=2,
        )
        + "\n"
    )
    save_file(state, str(out / "adapter_model.safetensors"))
    return out


def frobenius_norm_state(state: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(t.float().pow(2).sum()) for t in state.values()))


def lora_products(state: dict[str, torch.Tensor], adapter_config: dict[str, Any]) -> dict[str, torch.Tensor]:
    """``scaling · B @ A`` per LoRA module (rsLoRA-aware), keyed by the module prefix.

    Raises ``ValueError`` when the state holds no A/B pair or a factor without its partner,
    rather than returning a partial set of products.
    """
    rank = int(adapter_config["r"])
    alpha = float(adapter_config.get("lora_alpha", rank))
    scaling = alpha / math.sqrt(rank) if adapter_config.get("use_rslora") else alpha / rank
    a_keys = {key for key in state if ".lora_A." in key}
    b_keys = {key for key in state if ".lora_B." in key}
    paired_b = {key.replace(".lora_A.", ".lora_B.") for key in a_keys}
    if not a_keys or paired_b != b_keys:
        unpaired = sorted(paired_b ^ b_keys)
        raise ValueError(
            f"LoRA products need matched lora_A/lora_B factors; found {len(a_keys)} A and "
            f"{len(b_keys)} B keys, unpaired: {unpaired[:4]}. Pass the full adapter state dict."
        )
    return {
        key.split(".lora_A.")[0]: scaling * (state[key.replace(".lora_A.", ".lora_B.")].float() @ state[key].float())
        for key in sorted(a_keys)
    }


def lora_delta_norm(state: dict[str, torch.Tensor], adapter_config: dict[str, Any]) -> float:
    """‖ΔW‖_F over every ``scaling · B @ A`` pair, the units a residual export reports as ``delta_norm``.

    The stacked A/B factor norm depends on how the product is split between the factors,
    so it is not comparable with a residual's ΔW norm. Raises as ``lora_products`` does.
    """
    return frobenius_norm_state(lora_products(state, adapter_config))


def export_editor_lora(
    *,
    work_dir: Path | str,
    user: str | None = None,
    rule_type: str | None = None,
    rule_weight: float | None = None,
    description: str | None = None,
    base_model: str = DEFAULT_BASE_MODEL,
    editor_repo: str = DEFAULT_EDITOR_REPO,
    editor_file: str = DEFAULT_EDITOR_FILE,
    embed_model: str = DEFAULT_EMBED_MODEL,
    editor: EditorNet | None = None,
    embedding: torch.Tensor | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Infer one editor leaf adapter from a user id or explicit rule text."""
    if user is not None:
        if user not in USER_RULES:
            raise ValueError(f"unknown user {user!r}; expected one of {sorted(USER_RULES)}")
        rule = USER_RULES[user]
        rule_type = rule_type or rule["rule_type"]
        rule_weight = float(rule_weight if rule_weight is not None else rule["weight"])
        description = description or rule["description"]
    if rule_type is None or description is None:
        raise ValueError("export_editor_lora needs user= or rule_type+description")
    if rule_weight is None:
        rule_weight = 0.9

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "editor_leaf"
    model = editor or load_editor(repo_id=editor_repo, filename=editor_file, device=device)
    emb = embedding if embedding is not None else embed_rule_text([description], model_id=embed_model)[0]
    state = predict_lora_state(
        model,
        embedding=emb,
        rule_type=rule_type,
        weight=rule_weight,
        device=device,
    )
    rank = int(model.config["lora_rank"])
    editor_kind = model.config.get("kind") or "hub_rule_lora"
    target_modules = list(MODULE_IDS if editor_kind == LEAF_PATCH_KIND else HUB_MODULE_IDS)
    adapter_dir = write_editor_adapter(
        state,
        out_dir=out,
        base_model=base_model,
        rank=rank,
        target_modules=target_modules,
    )
    adapter_config = json.loads((adapter_dir / "adapter_config.json").read_text())
    delta_norm = lora_delta_norm(state, adapter_config)
    factor_norm = frobenius_norm_state(state)
    energy = {
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "verdict": "editor",
        "kept_weighted": None,
        "kept_weighted_at": {},
    }
    gate = {
        "ok": True,
        "rank": rank,
        "min_kept": None,
        "kept": None,
        "reason": "editor_inferred",
    }
    # Leaf-patch ckpts are local; do not claim the Hub try-1 repo as their source.
    hub_repo = None if editor_kind == LEAF_PATCH_KIND else editor_repo
    hub_file = None if editor_kind == LEAF_PATCH_KIND else editor_file
    payload = {
        "kind": "editor",
        "method": "editor",
        "editor_kind": editor_kind,
        "base_model": base_model,
        "editor_repo": hub_repo,
        "editor_file": hub_file,
        "embed_model": embed_model,
        "user": user,
        "rule_type": rule_type,
        "rule_weight": rule_weight,
        "description": description,
        "adapter_out": str(out),
        "rank": rank,
        "target_modules": target_modules,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
        "factor_norm": factor_norm,
        "n_tensors": len(state),
    }
    (work / "editor_meta.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def train_editor(
    *,
    target_adapter: Path | str,
    description: str,
    rule_type: str = "Persona",
    rule_weight: float = 0.9,
    out_ckpt: Path | str,
    steps: int = DEFAULT_HUB_TRAIN_STEPS,
    lr: float = 1e-3,
    editor_repo: str = DEFAULT_EDITOR_REPO,
    editor_file: str = DEFAULT_EDITOR_FILE,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
) -> dict[str, Any]:
    """Light regression of Hub hypernet tiles onto a target PEFT adapter (k/v exact)."""
    target = Path(target_adapter)
    model = load_editor(repo_id=editor_repo, filename=editor_file, device=device)
    model.train()
    emb = embed_rule_text([description], model_id=embed_model)[0].to(device)
    type_id = torch.tensor([RULE_TYPE_IDS[rule_type]], device=device)
    w = torch.tensor([float(rule_weight)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Average k/v targets across layers (Hub hypernet is layer-shared; attn-only).
    rank = int(model.config["lora_rank"])
    attn = extract_attn_targets(target, rank=rank)
    targets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in ("k_proj", "v_proj"):
        layer_map = attn.get(module) or {}
        if not layer_map:
            continue
        layers = sorted(int(k) for k in layer_map)
        a_mean = torch.stack([layer_map[str(layer)][0] for layer in layers]).mean(0).to(device)
        b_mean = torch.stack([layer_map[str(layer)][1] for layer in layers]).mean(0).to(device)
        targets[module] = (a_mean, b_mean)

    if not targets:
        raise ValueError(f"no k_proj/v_proj tensors found in {target}")

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = emb.new_zeros(())
        for module, (a_t, b_t) in targets.items():
            mid = HUB_MODULE_IDS[module]
            a_p, b_p = model(emb.unsqueeze(0), type_id, torch.tensor([mid], device=device), w)
            loss = loss + ((a_p[0] - a_t) ** 2).mean() + ((b_p[0] - b_t) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    out = Path(out_ckpt)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, out)
    model.eval()
    return {
        "out_ckpt": str(out),
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "loss_curve": losses[:: max(1, len(losses) // 16)],
        "modules": sorted(targets),
        "description": description,
        "rule_type": rule_type,
        "editor_kind": "hub_rule_lora",
    }


def train_leaf_patch_editor(
    *,
    examples: list[dict[str, Any]],
    out_ckpt: Path | str,
    steps: int = DEFAULT_LEAF_PATCH_STEPS,
    lr: float = 1e-3,
    rank: int = 8,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Joint MSE distill of ``LeafPatchHypernetwork`` onto residual/GD attn+MLP adapters.

    Each example needs ``target_adapter``, ``description`` (or ``descriptions``),
    ``rule_type``, and ``rule_weight``. Targets cover all seven MODULE_IDS.
    """
    if not examples:
        raise ValueError("train_leaf_patch_editor needs at least one example")

    model = LeafPatchHypernetwork(default_leaf_patch_config(rank=rank))
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    packed: list[dict[str, Any]] = []
    all_texts: list[str] = []
    text_index: list[tuple[int, int]] = []
    for ex_i, ex in enumerate(examples):
        texts = list(ex.get("descriptions") or [ex["description"]])
        for t_i, text in enumerate(texts):
            text_index.append((ex_i, t_i))
            all_texts.append(str(text))
        packed.append(
            {
                "rule_type": ex.get("rule_type") or "Persona",
                "rule_weight": float(ex.get("rule_weight") if ex.get("rule_weight") is not None else 0.9),
                "targets": extract_lora_targets(ex["target_adapter"], rank=rank, modules=MODULE_IDS),
                "target_adapter": str(ex["target_adapter"]),
            }
        )

    embeds = embed_rule_text(all_texts, model_id=embed_model)
    emb_by_ex_text = dict(zip(text_index, embeds, strict=True))

    losses: list[float] = []
    for _ in range(steps):
        pick = int(torch.randint(0, len(text_index), (1,), generator=rng).item())
        ex_i, t_i = text_index[pick]
        ex = packed[ex_i]
        emb = emb_by_ex_text[(ex_i, t_i)].to(device)
        type_id = torch.tensor([RULE_TYPE_IDS[ex["rule_type"]]], device=device)
        w = torch.tensor([ex["rule_weight"]], dtype=torch.float32, device=device)
        opt.zero_grad(set_to_none=True)
        loss = emb.new_zeros(())
        n_terms = 0
        for module, layer_map in ex["targets"].items():
            if not layer_map:
                continue
            layers = sorted(int(k) for k in layer_map)
            layer_ids = torch.tensor(layers, device=device)
            n = len(layers)
            emb_b = emb.unsqueeze(0).expand(n, -1)
            type_b = type_id.expand(n)
            w_b = w.expand(n)
            a_p, b_p = model.forward_module(emb_b, type_b, layer_ids, module, w_b)
            a_t = torch.stack([layer_map[str(layer)][0] for layer in layers]).to(device)
            b_t = torch.stack([layer_map[str(layer)][1] for layer in layers]).to(device)
            loss = loss + ((a_p - a_t) ** 2).mean() + ((b_p - b_t) ** 2).mean()
            n_terms += 1
        if n_terms == 0:
            raise ValueError("no attn+MLP targets available for leaf-patch train step")
        loss = loss / n_terms
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    out = Path(out_ckpt)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": model.config}, out)
    model.eval()
    return {
        "out_ckpt": str(out),
        "steps": steps,
        "final_loss": losses[-1] if losses else None,
        "loss_curve": losses[:: max(1, len(losses) // 16)],
        "rank": rank,
        "n_layers": int(model.config["num_layers"]),
        "n_modules": len(MODULE_IDS),
        "modules": sorted(MODULE_IDS),
        "n_examples": len(examples),
        "n_text_rows": len(all_texts),
        "targets": [p["target_adapter"] for p in packed],
        "editor_kind": LEAF_PATCH_KIND,
    }
