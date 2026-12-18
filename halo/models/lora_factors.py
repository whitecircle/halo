"""Saved LoRA factor products and the hypernetworks that predict an adapter."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from sentence_transformers import SentenceTransformer

DEFAULT_EDITOR_REPO = "broadfield-dev/hypernetwork-qwen3-0.6b-r16-n180"

DEFAULT_EDITOR_FILE = "hypernetwork_best.pt"

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_BASE_MODEL = "Qwen/Qwen3-0.6B"

DEFAULT_HUB_TRAIN_STEPS = 64

DEFAULT_LEAF_PATCH_STEPS = 400

LEAF_PATCH_KIND = "leaf_patch"

RULE_TYPE_IDS = {
    "Tone": 0,
    "Constraint": 1,
    "Safety": 2,
    "Format": 3,
    "Persona": 4,
    "Knowledge": 5,
}

HUB_MODULE_IDS = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}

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

ATTN_WIDE = 2048

ATTN_HIDDEN = 1024

MLP_INTERMEDIATE = 3072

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


def embed_rule_text(texts: list[str], *, model_id: str = DEFAULT_EMBED_MODEL) -> torch.Tensor:
    """Sentence embedding for rule strings (384-d MiniLM by default)."""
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
