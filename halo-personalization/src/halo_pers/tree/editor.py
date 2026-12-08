"""Small HF LoRA hypernetwork editor → PEFT AdapterPatch leaf.

Checkpoint: ``broadfield-dev/hypernetwork-qwen3-0.6b-r16-n180`` (~10M params).
Embeds a rule string (MiniLM-L6, 384-d), predicts per-module ΔA/ΔB tiles, and
writes a PEFT LoRA on ``Qwen/Qwen3-0.6B`` attention projections.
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

# Matches broadfield rule_metadata.rule_type_id.
RULE_TYPE_IDS = {
    "Tone": 0,
    "Constraint": 1,
    "Safety": 2,
    "Format": 3,
    "Persona": 4,
    "Knowledge": 5,
}

# Hypernet layer_id slots → attention module (target_modules order).
MODULE_IDS = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}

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

QWEN3_06B_NUM_LAYERS = 28
# q_proj out / o_proj in are 2048; hypernet tiles are 1024-wide.
ATTN_WIDE = 2048
ATTN_HIDDEN = 1024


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


def _editor_from_ckpt(
    ckpt: Any,
    *,
    device: str | torch.device,
    path: str | Path,
) -> RuleLoRAHypernetwork:
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "config" not in ckpt:
        raise ValueError(f"editor checkpoint missing state_dict/config: {path}")
    model = RuleLoRAHypernetwork(ckpt["config"])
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
    return _editor_from_ckpt(ckpt, device=device, path=path)


def load_editor_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
) -> RuleLoRAHypernetwork:
    """Load a local fine-tuned editor checkpoint (``state_dict`` + ``config``)."""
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
    """Map 1024-wide hypernet tiles into Qwen3-0.6B q/k/v/o LoRA shapes."""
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
    raise ValueError(f"unsupported editor module {module!r}")


def _adapter_config(*, base_model: str, rank: int, lora_alpha: int) -> dict[str, Any]:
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
        "target_modules": list(MODULE_IDS),
        "init_lora_weights": True,
        "layers_to_transform": None,
        "layers_pattern": None,
        "rank_pattern": {},
        "alpha_pattern": {},
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
    }


def predict_lora_state(
    editor: RuleLoRAHypernetwork,
    *,
    embedding: torch.Tensor,
    rule_type: str,
    weight: float,
    num_layers: int = QWEN3_06B_NUM_LAYERS,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Predict PEFT state_dict tensors for all decoder layers × attn modules."""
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
        tiles: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for module, mid in MODULE_IDS.items():
            a, b = editor(emb, type_id, torch.tensor([mid], device=device), w)
            tiles[module] = (a[0].cpu(), b[0].cpu())
        for layer in range(num_layers):
            for module, (a_tile, b_tile) in tiles.items():
                a, b = _place_tile(module=module, a_tile=a_tile, b_tile=b_tile)
                prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
                # Clone so safetensors does not see cross-layer shared storage.
                state[f"{prefix}.lora_A.weight"] = a.contiguous().clone()
                state[f"{prefix}.lora_B.weight"] = b.contiguous().clone()
    return state


def write_editor_adapter(
    state: dict[str, torch.Tensor],
    *,
    out_dir: Path | str,
    base_model: str = DEFAULT_BASE_MODEL,
    rank: int,
    lora_alpha: int | None = None,
) -> Path:
    """Write PEFT adapter_config.json + adapter_model.safetensors."""
    from safetensors.torch import save_file  # noqa: PLC0415

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    alpha = int(lora_alpha if lora_alpha is not None else 2 * rank)
    (out / "adapter_config.json").write_text(
        json.dumps(_adapter_config(base_model=base_model, rank=rank, lora_alpha=alpha), indent=2) + "\n"
    )
    save_file(state, str(out / "adapter_model.safetensors"))
    return out


def frobenius_norm_state(state: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(t.float().pow(2).sum()) for t in state.values()))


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
    editor: RuleLoRAHypernetwork | None = None,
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
    write_editor_adapter(state, out_dir=out, base_model=base_model, rank=rank)
    delta_norm = frobenius_norm_state(state)
    energy = {
        "delta_norm": delta_norm,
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
    payload = {
        "kind": "editor",
        "method": "editor",
        "base_model": base_model,
        "editor_repo": editor_repo,
        "editor_file": editor_file,
        "embed_model": embed_model,
        "user": user,
        "rule_type": rule_type,
        "rule_weight": rule_weight,
        "description": description,
        "adapter_out": str(out),
        "rank": rank,
        "energy": energy,
        "gate": gate,
        "delta_norm": delta_norm,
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
    steps: int = 64,
    lr: float = 1e-3,
    editor_repo: str = DEFAULT_EDITOR_REPO,
    editor_file: str = DEFAULT_EDITOR_FILE,
    embed_model: str = DEFAULT_EMBED_MODEL,
    device: str = "cpu",
) -> dict[str, Any]:
    """Light regression of hypernet tiles onto a target PEFT adapter (k/v exact)."""
    from safetensors.torch import load_file  # noqa: PLC0415

    target = Path(target_adapter)
    state = load_file(str(target / "adapter_model.safetensors"))
    model = load_editor(repo_id=editor_repo, filename=editor_file, device=device)
    model.train()
    emb = embed_rule_text([description], model_id=embed_model)[0].to(device)
    type_id = torch.tensor([RULE_TYPE_IDS[rule_type]], device=device)
    w = torch.tensor([float(rule_weight)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    def _find_pair(layer: int, module: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        suffixes = (
            f"layers.{layer}.self_attn.{module}.lora_A.weight",
            f"layers.{layer}.self_attn.{module}.lora_A.default.weight",
        )
        for a_key in state:
            if not a_key.endswith(suffixes[0]) and not a_key.endswith(suffixes[1]):
                continue
            b_key = a_key.replace("lora_A", "lora_B")
            if b_key not in state:
                continue
            return state[a_key].float(), state[b_key].float()
        return None

    # Average k/v targets across layers (hypernet is layer-shared).
    rank = int(model.config["lora_rank"])
    cols = int(model.config["lora_a_cols"])
    targets: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in ("k_proj", "v_proj"):
        a_list = []
        b_list = []
        for layer in range(QWEN3_06B_NUM_LAYERS):
            pair = _find_pair(layer, module)
            if pair is None:
                continue
            a, b = pair
            # Pad / crop rank to editor rank.
            a_pad = torch.zeros(rank, cols)
            b_pad = torch.zeros(cols, rank)
            r_use = min(rank, a.shape[0])
            c_use = min(cols, a.shape[1], b.shape[0])
            a_pad[:r_use, :c_use] = a[:r_use, :c_use]
            b_pad[:c_use, :r_use] = b[:c_use, :r_use]
            a_list.append(a_pad)
            b_list.append(b_pad)
        if a_list:
            targets[module] = (torch.stack(a_list).mean(0).to(device), torch.stack(b_list).mean(0).to(device))

    if not targets:
        raise ValueError(f"no k_proj/v_proj tensors found in {target}")

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = emb.new_zeros(())
        for module, (a_t, b_t) in targets.items():
            mid = MODULE_IDS[module]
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
    }
