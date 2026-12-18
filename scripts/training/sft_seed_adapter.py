#!/usr/bin/env python
"""Halo SFT with shared LoRA as weight init only (no Trainer resume).

Sets ``HALO_SEED_ADAPTER`` to a PEFT adapter directory, patches
``build_peft_model`` so after Halo wraps the base with a fresh LoRA it copies
those tensors through ``restore_adapters``, then runs ``scripts/training/sft.py``
with no ``resume_from_checkpoint``. Optimizer and schedule start from zero.

Usage (inside Halo image)::

    HALO_SEED_ADAPTER=/pkg/adapters/shared \\
      python /pkg/halo_sft_seed_adapter.py /pkg/configs/leaf.yaml
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

from halo.env import env_str


def _install_seed_patch(seed: str) -> None:
    from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: PLC0415
    from halo.model_loading.parallel import peft_setup  # noqa: PLC0415

    original = peft_setup.build_peft_model

    def build_peft_model(model, peft_config, args, *, merge_existing: bool = True):
        model, casted = original(model, peft_config, args, merge_existing=merge_existing)
        restored = restore_adapters(seed, model, is_cp_mode=False)
        if restored is None:
            raise RuntimeError(
                f"HALO_SEED_ADAPTER={seed!r} held no adapter weight file; refuse to train from random LoRA init"
            )
        sys.stdout.write(f"SEEDED_ADAPTER seed={seed} restored_from={restored}\n")
        sys.stdout.flush()
        dump_dir = env_str("HALO_DUMP_SEED_AFTER_RESTORE")
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(dump_dir, safe_serialization=True)
            sys.stdout.write(f"DUMPED_SEED_AFTER_RESTORE dir={dump_dir}\n")
            sys.stdout.flush()
            os._exit(0)
        return model, casted

    peft_setup.build_peft_model = build_peft_model


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(f"usage: {sys.argv[0]} <halo-sft-config.yaml>")
    seed = env_str("HALO_SEED_ADAPTER")
    if not seed:
        raise SystemExit("HALO_SEED_ADAPTER must point at a PEFT adapter directory")
    if not os.path.isdir(seed):
        raise SystemExit(f"HALO_SEED_ADAPTER is not a directory: {seed}")

    _install_seed_patch(seed)

    config = sys.argv[1]
    sft_script = env_str("HALO_SFT_SCRIPT", "/workspace/scripts/training/sft.py")
    sys.argv = [sft_script, config, *sys.argv[2:]]
    sys.stdout.write(f"RUNNING seeded Halo SFT script={sft_script} config={config} seed={seed}\n")
    sys.stdout.flush()
    runpy.run_path(sft_script, run_name="__main__")


if __name__ == "__main__":
    main()
