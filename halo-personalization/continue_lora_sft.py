"""CLI: continue LoRA SFT from a parent adapter (wraps ``halo_pers.tree.gd.train_gd_leaf``)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(_SRC))

from halo_pers.tree.gd import train_gd_leaf  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", type=Path, required=True, help="Parent PEFT adapter")
    parser.add_argument("--data", type=Path, required=True, help="JSONL with messages")
    parser.add_argument("--output", type=Path, required=True, help="Adapter output directory")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()

    out = train_gd_leaf(
        base_model=args.base,
        parent_adapter=args.adapter,
        train_data=args.data,
        out_dir=args.output,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        max_length=args.max_length,
        lr=args.lr,
        seed=args.seed,
    )
    sys.stdout.write(f"{out}\n")


if __name__ == "__main__":
    main()
