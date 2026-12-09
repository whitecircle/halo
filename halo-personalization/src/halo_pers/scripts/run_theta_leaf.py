"""CLI: Theta encode/decode of a seed LoRA → AdapterPatch (+ optional four-way)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from halo_pers.eval.four_way import run_residual_candidate_four_way, summarize_four_way  # noqa: E402
from halo_pers.io import read_jsonl  # noqa: E402
from halo_pers.store.db import RunStore  # noqa: E402
from halo_pers.tree.theta_lora import DEFAULT_BASE_MODEL, DEFAULT_THETA_REPO  # noqa: E402
from halo_pers.tree.update import THETA, LeafContext, update_leaf  # noqa: E402
from halo_pers.wsp.residual import write_matched_random_lora  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--seed-adapter", type=Path, required=True, help="PEFT LoRA dir to encode")
    p.add_argument("--user", choices=("u1", "u2"))
    p.add_argument("--description")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--theta-repo", default=DEFAULT_THETA_REPO)
    p.add_argument("--device", default="cuda")
    p.add_argument("--merged-shared", type=Path, help="Merged shared weights for residual-style four-way")
    p.add_argument("--shared-adapter", type=Path, help="Shared PEFT adapter for placebo arm")
    p.add_argument("--cases", type=Path, help="JSONL cases for four-way")
    p.add_argument("--store", type=Path, default=ROOT / "store" / "wse" / "runs.sqlite")
    args = p.parse_args(argv)

    if args.user is None and args.description is None:
        raise SystemExit("need --user or --description")

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    ctx = LeafContext(
        branch_path=("0",),
        parent_adapters=(str(args.shared_adapter) if args.shared_adapter else "shared",),
        task_batch=str(args.cases) if args.cases else None,
        base_model=args.base_model,
        method=THETA,
        user_adapter=str(args.seed_adapter),
        work_dir=str(work),
        user=args.user,
        theta_description=args.description,
        theta_repo=args.theta_repo,
        theta_device=args.device,
    )
    store = RunStore(args.store)
    run = store.start_run("theta_leaf", meta={"user": args.user, "theta_repo": args.theta_repo})
    try:
        patch = update_leaf(ctx)
        payload = {
            "delta_lora": patch.delta_lora,
            "energy": patch.energy,
            "gate": patch.gate,
            "accepted": patch.accepted,
            "method": patch.method,
        }
        meta_path = work / "theta_meta.json"
        if meta_path.is_file():
            payload["theta"] = json.loads(meta_path.read_text())
        store.add_result(run.id, subject=args.user or "rule", kind="theta_export", payload=payload)

        out: dict = {"run_id": run.id, "patch": payload}
        if args.cases and args.merged_shared and args.shared_adapter and patch.delta_lora:
            cases = [c for c in read_jsonl(args.cases) if args.user is None or c.get("user") == args.user]
            random_dir = work / "theta_random"
            if not random_dir.exists():
                write_matched_random_lora(template_adapter=patch.delta_lora, out_dir=random_dir, seed=0)
            four = run_residual_candidate_four_way(
                base_model=args.base_model,
                shared_adapter=args.shared_adapter,
                residual_adapter=patch.delta_lora,
                merged_shared=args.merged_shared,
                cases=cases,
                random_dir=random_dir,
            )
            out["four_way"] = summarize_four_way(four["cases"])
            store.add_result(run.id, subject=args.user or "rule", kind="four_way_prediction", payload=out["four_way"])
            store.finish_run(run.id, meta_update={"four_way": out["four_way"]})
        else:
            store.finish_run(run.id, meta_update={"theta": payload})

        (work / "theta_leaf_report.json").write_text(json.dumps(out, indent=2) + "\n")
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
    except Exception:
        store.finish_run(run.id, status="failed")
        raise
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
