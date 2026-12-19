"""CLI: residual extract."""

from __future__ import annotations

import argparse
from pathlib import Path

from halo.checkpoint.tools.delta_lora import export_residual_lora
from halo.entrypoints.response_scores import record_scores
from halo.entrypoints.run_store import RunStore

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="Qwen/Qwen3-0.6B")
    p.add_argument("--shared-adapter", type=Path, required=True)
    p.add_argument("--user-adapter", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--gate-rank", type=int, default=16)
    p.add_argument("--min-kept", type=float, default=0.70)
    p.add_argument("--store", type=Path, default=ROOT / "store" / "wse" / "runs.sqlite")
    p.add_argument("--wsp-root", type=Path, default=None)
    p.add_argument("--cases", type=Path, help="JSONL of externally scored responses")
    args = p.parse_args(argv)

    store = RunStore(args.store)
    run = store.start_run(
        "residual_compare",
        meta={
            "base": args.base,
            "shared": str(args.shared_adapter),
            "user": str(args.user_adapter),
            "rank": args.rank,
        },
    )
    try:
        residual = export_residual_lora(
            base_model=args.base,
            shared_adapter=args.shared_adapter,
            user_adapter=args.user_adapter,
            work_dir=args.work_dir,
            rank=args.rank,
            wsp_root=args.wsp_root,
            min_kept_at=args.min_kept,
            gate_rank=args.gate_rank,
        )
        gate = residual.get("gate") or {}
        store.add_result(
            run.id,
            subject="residual",
            kind="residual_export",
            payload={
                k: residual[k]
                for k in (
                    "adapter_out",
                    "merged_shared",
                    "verdict",
                    "kept_weighted",
                    "kept_weighted_at",
                    "delta_norm",
                    "rank",
                    "gate",
                )
                if k in residual
            },
            metrics={
                "kept_weighted": residual.get("kept_weighted"),
                "gate_ok": 1.0 if gate.get("ok") else 0.0,
                "rank": residual.get("rank"),
            },
        )
        meta = {"residual": store.results(run.id)[-1].payload}
        if args.cases:
            meta["scores"] = record_scores(store, run.id, args.cases)
        store.finish_run(run.id, meta_update=meta)

        return 0
    except Exception as e:
        store.finish_run(run.id, status="failed", meta_update={"error": str(e)[:500]})
        raise
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
