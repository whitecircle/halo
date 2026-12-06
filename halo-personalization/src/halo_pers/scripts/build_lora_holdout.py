# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers>=4.51.0",
#   "peft",
#   "accelerate",
#   "safetensors",
# ]
# ///
"""CLI: score LoRAs A/B/C into the experiment store; freeze holdout result rows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

def _ensure_pkg() -> None:
    candidates: list[Path] = [Path("/bucket/hp/src")]
    here = Path(__file__).resolve()
    # Local checkout: .../src/halo_pers/scripts/this.py → parents[2] == src
    if len(here.parents) > 2:
        candidates.append(here.parents[2])
    for c in candidates:
        if (c / "halo_pers").is_dir():
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            return
    raise ModuleNotFoundError(
        "halo_pers not found; expected /bucket/hp/src or src/ next to package"
    )


_ensure_pkg()

from halo_pers.eval.inference import AdapterRunner
from halo_pers.eval.lora_scores import score_loras_into_store
from halo_pers.io import read_jsonl
from halo_pers.adapters import ADAPTERS
from halo_pers.store.db import RunStore, default_store_path


def _parse_adapter(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {spec!r}")
    name, _, path = spec.partition("=")
    name = name.strip()
    if name not in ADAPTERS:
        raise argparse.ArgumentTypeError(f"adapter name must be one of {ADAPTERS}, got {name!r}")
    return name, Path(path.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument(
        "--adapter",
        action="append",
        required=True,
        type=_parse_adapter,
        metavar="NAME=PATH",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--store", type=Path, default=default_store_path())
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args(argv)

    adapters = dict(args.adapter)
    missing = [a for a in ADAPTERS if a not in adapters]
    if missing:
        parser.error(f"need adapters for {missing}")

    cases = read_jsonl(args.cases)
    store = RunStore(args.store)

    def runner_factory(path: Path) -> AdapterRunner:
        return AdapterRunner(
            model_name=args.model,
            adapter_path=path,
            max_new_tokens=args.max_new_tokens,
        )

    try:
        run_id, holdout = score_loras_into_store(
            store,
            cases,
            adapters=adapters,
            model_name=args.model,
            runner_factory=runner_factory,
        )
        run = store.get_run(run_id)
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "n_holdout": len(holdout),
                    "store": str(args.store),
                    "status": run.status,
                    "summary": run.meta.get("summary"),
                },
                indent=2,
            )
        )
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
