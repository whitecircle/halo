"""CLI: residual extract (+ optional four-way on --cases)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from halo_pers.eval.four_way import summarize_four_way  # noqa: E402
from halo_pers.eval.inference import AdapterRunner  # noqa: E402
from halo_pers.io import read_jsonl  # noqa: E402
from halo_pers.store.db import RunStore  # noqa: E402
from halo_pers.wsp.residual import export_residual_lora, write_matched_random_lora  # noqa: E402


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
    p.add_argument("--cases", type=Path, default=None)
    p.add_argument("--random-seed", type=int, default=0)
    p.add_argument("--extract-only", action="store_true")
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
        out: dict = {"run_id": run.id, "residual": store.results(run.id)[-1].payload}

        if args.cases and not args.extract_only:
            residual_dir = Path(residual["adapter_out"])
            merged = Path(residual["merged_shared"])
            random_dir = args.work_dir / f"random_r{args.rank}_s{args.random_seed}"
            if not random_dir.exists():
                write_matched_random_lora(template_adapter=residual_dir, out_dir=random_dir, seed=args.random_seed)
            specs = {
                "baseline": (args.base, None),
                "placebo": (args.base, args.shared_adapter),
                "candidate": (str(merged), residual_dir),
                "random": (str(merged), random_dir),
            }
            graded = {}
            for arm, (model, adapter) in specs.items():
                runner = AdapterRunner(model_name=model, adapter_path=adapter)
                try:
                    graded[arm] = list(runner.predict_cases(read_jsonl(args.cases)))
                finally:
                    runner.close()
                for row in graded[arm]:
                    store.add_result(
                        run.id,
                        case_id=row["id"],
                        subject=arm,
                        kind="four_way_prediction",
                        payload=row,
                        metrics={"preferred": row["preferred"], "lora_score": row["lora_score"]},
                    )
            out["four_way"] = summarize_four_way(graded)
            store.finish_run(run.id, meta_update={"four_way": out["four_way"]})
        else:
            store.finish_run(run.id, meta_update={"residual": out["residual"]})

        return 0
    except Exception as e:
        store.finish_run(run.id, status="failed", meta_update={"error": str(e)[:500]})
        raise
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
