"""Weight-edit keep/undo with live TextWorld rollouts on Qwen3 LoRA.

``--device cpu`` leaves the model on CPU. ``--device cuda`` requires CUDA.
``--device auto`` uses CUDA when it is available.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_PERS_SRC = Path(__file__).resolve().parents[2]
if str(_PERS_SRC) not in sys.path:
    sys.path.insert(0, str(_PERS_SRC))

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from halo.log import configure_cli_logging  # noqa: E402
from halo.trainers.weight_edit.trainer import STATE_FILENAME, WeightEditTrainer  # noqa: E402
from halo_pers.envs.textworld_rollout import rollout_score_closure  # noqa: E402


def resolve_pilot_device(requested: str, *, cuda_available: bool) -> str:
    """``auto`` picks cuda when ``cuda_available``, else cpu. ``cuda`` raises when it is not."""
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise RuntimeError(
            "run_textworld_rollout_pilot --device cuda needs a CUDA device, and torch.cuda.is_available() is false."
        )
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"--device must be auto, cpu, or cuda, got {requested!r}.")
    return requested


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--sigma", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-seeds", default="10,11")
    parser.add_argument("--rollout-seed-base", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    configure_cli_logging()
    args = parse_args()
    episode_seeds = [int(part) for part in args.episode_seeds.split(",") if part.strip()]
    import torch  # noqa: PLC0415

    dtype = getattr(torch, args.dtype)
    device_name = resolve_pilot_device(args.device, cuda_available=torch.cuda.is_available())
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    lora = get_peft_model(
        base,
        LoraConfig(
            r=8,
            lora_alpha=32,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        ),
    )
    device = torch.device(device_name)
    lora.to(device)
    lora.eval()

    rollout_closure = rollout_score_closure(
        lora,
        tokenizer,
        episode_seeds,
        rollout_seed_base=args.rollout_seed_base,
        temperature=args.temperature,
    )
    trainer = WeightEditTrainer(
        model=lora,
        rollout_score_fn=rollout_closure,
        steps=args.steps,
        sigma=args.sigma,
        seed=args.seed,
        output_dir=str(args.output_dir),
        model_revision=args.revision,
        dataset="textworld_two_room_live",
    )
    t0 = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - t0
    state_path = args.output_dir / STATE_FILENAME
    state = json.loads(state_path.read_text()) if state_path.is_file() else None
    payload = {
        "command_argv": sys.argv,
        "exit_status": 0,
        "elapsed_seconds": elapsed,
        "start_score": result["start_score"],
        "final_score": result["final_score"],
        "kept": result["kept"],
        "history": result["history"],
        "adapter_dir": str(args.output_dir),
        "state_file": str(state_path) if state else None,
        "state": state,
        "episode_seeds": episode_seeds,
        "rollout_seed_base": args.rollout_seed_base,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dtype": args.dtype,
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
