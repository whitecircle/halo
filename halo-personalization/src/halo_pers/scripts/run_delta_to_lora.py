"""CLI: PEFT Halo LoRA → WSP-Lang delta_to_lora; log energy/verdict in the store."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from halo_pers.store.db import RunStore
from halo_pers.wsp.delta_to_lora import delta_to_lora_from_peft


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter", type=Path, required=True, help="PEFT adapter dir")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--store", type=Path, default=ROOT / "store" / "wse" / "runs.sqlite")
    p.add_argument("--subject", default="A", help="LoRA label for store rows (A/B/C)")
    p.add_argument("--wsp-root", type=Path, default=None)
    args = p.parse_args(argv)

    store = RunStore(args.store)
    run = store.start_run(
        "delta_to_lora",
        meta={
            "base": args.base,
            "adapter": str(args.adapter),
            "rank": args.rank,
            "subject": args.subject,
        },
    )
    try:
        result = delta_to_lora_from_peft(
            base_model=args.base,
            adapter_path=args.adapter,
            work_dir=args.work_dir,
            rank=args.rank,
            wsp_root=args.wsp_root,
        )
        store.add_result(
            run.id,
            subject=args.subject,
            kind="delta_to_lora",
            payload=result,
            metrics={
                "kept_weighted": result.get("kept_weighted"),
                "kept_weighted_at_16": (result.get("kept_weighted_at") or {}).get("16"),
                "delta_norm": result.get("delta_norm"),
                "rank": result.get("rank"),
                "verdict": 1.0 if result.get("verdict") == "likely" else 0.0,
            },
        )
        store.finish_run(run.id, meta_update={"result": {
            "verdict": result.get("verdict"),
            "kept_weighted": result.get("kept_weighted"),
            "kept_weighted_at": result.get("kept_weighted_at"),
            "adapter_out": result.get("adapter_out"),
        }})
        print(json.dumps({"run_id": run.id, **{k: result.get(k) for k in (
            "verdict", "kept_weighted", "kept_weighted_at", "delta_norm",
            "matrices", "rank", "adapter_out",
        )}}, indent=2))
        return 0
    except Exception as e:
        store.finish_run(run.id, status="failed", meta_update={"error": str(e)[:500]})
        raise
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
