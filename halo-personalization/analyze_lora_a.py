"""Cosine alignment of LoRA A (down-projection) matrices across adapters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def load_a_tensors(adapter_dir: Path) -> dict[str, torch.Tensor]:
    path = adapter_dir / "adapter_model.safetensors"
    state = load_file(str(path))
    out = {}
    for key, value in state.items():
        # PEFT keys look like: base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
        if "lora_A" in key and key.endswith("weight"):
            out[key] = value.detach().float().cpu().reshape(-1)
    if not out:
        raise SystemExit(f"No lora_A weights in {path}")
    return out


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm() * b.norm())
    if denom == 0:
        return float("nan")
    return float(torch.dot(a, b) / denom)


def compare(name_a: str, tensors_a: dict[str, torch.Tensor], name_b: str, tensors_b: dict[str, torch.Tensor]):
    keys = sorted(set(tensors_a) & set(tensors_b))
    if not keys:
        raise SystemExit(f"No overlapping A keys between {name_a} and {name_b}")
    per = {k: cosine(tensors_a[k], tensors_b[k]) for k in keys}
    vals = list(per.values())
    return {
        "pair": [name_a, name_b],
        "n_modules": len(keys),
        "mean_cosine": sum(vals) / len(vals),
        "min_cosine": min(vals),
        "max_cosine": max(vals),
        "per_module": per,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", nargs=2, action="append", required=True, metavar=("NAME", "PATH"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    loaded = {name: load_a_tensors(Path(path)) for name, path in args.adapter}
    names = list(loaded)
    pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            pairs.append(compare(left, loaded[left], right, loaded[right]))

    # Flattened concat over all modules (same key order)
    key_order = sorted(next(iter(loaded.values())))
    flat = {name: torch.cat([loaded[name][k] for k in key_order]) for name in names}
    global_pairs = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            global_pairs.append(
                {"pair": [left, right], "global_cosine": cosine(flat[left], flat[right])}
            )

    result = {
        "adapters": {name: str(path) for name, path in args.adapter},
        "module_mean_pairs": [{k: v for k, v in p.items() if k != "per_module"} for p in pairs],
        "global_pairs": global_pairs,
        "module_detail": pairs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"module_mean_pairs": result["module_mean_pairs"], "global_pairs": global_pairs}, indent=2))
    print(f"A_ALIGN_DONE {args.out}")


if __name__ == "__main__":
    main()
