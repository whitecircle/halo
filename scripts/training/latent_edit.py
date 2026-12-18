"""CLI: Theta latent edit or round-trip from a seed LoRA, with an optional four-way grade."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from halo.checkpoint.tools.delta_lora import write_matched_random_lora
from halo.data.jsonl import read_jsonl
from halo.entrypoints.four_way_eval import run_residual_candidate_four_way, summarize_four_way
from halo.entrypoints.run_store import RunStore
from halo.models.latent_adapter import DEFAULT_THETA_REPO
from halo.models.lora_factors import DEFAULT_BASE_MODEL
from halo.trainers.latent_edit import (
    DEFAULT_EDIT_LR,
    DEFAULT_PREFERRED_PASSES,
    DEFAULT_PREFERRED_STEPS,
    DEFAULT_PRESCALE,
    DEFAULT_REFINE_STEPS,
    THETA_LATENT_EDIT,
    THETA_ROUNDTRIP,
    export_latent_recipe,
)

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--seed-adapter", type=Path, required=True, help="PEFT LoRA dir to encode")
    p.add_argument("--user", choices=("u1", "u2"))
    p.add_argument("--description")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--theta-repo", default=DEFAULT_THETA_REPO)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--merged-shared", type=Path, help="Merged shared weights for residual-style four-way / preferred GD"
    )
    p.add_argument("--train-data", type=Path, help="Preference JSONL for the preferred-loss steps")
    p.add_argument(
        "--recipe",
        choices=(THETA_LATENT_EDIT, THETA_ROUNDTRIP),
        default=THETA_LATENT_EDIT,
        help="latent_edit: Adam on Theta latents, seed kept exact; roundtrip: decode seed then SFT",
    )
    p.add_argument("--prescale", type=float, default=DEFAULT_PRESCALE, help="latent_edit: factor scale before encode")
    p.add_argument("--edit-lr", type=float, default=DEFAULT_EDIT_LR, help="latent_edit: Adam lr on the latents")
    p.add_argument(
        "--preferred-steps",
        type=int,
        default=DEFAULT_PREFERRED_STEPS,
        help="Preference-loss steps (latent edit or SFT; 0 disables)",
    )
    p.add_argument(
        "--preferred-passes",
        type=int,
        default=DEFAULT_PREFERRED_PASSES,
        help="roundtrip: Theta re-encode passes over the SFT budget",
    )
    p.add_argument(
        "--refine-steps",
        type=int,
        default=DEFAULT_REFINE_STEPS,
        help="roundtrip: recon MSE latent refine before preferred GD",
    )
    p.add_argument(
        "--condition-on-description",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="roundtrip: pass preference description into Theta AdaLN (default on)",
    )
    p.add_argument("--shared-adapter", type=Path, help="Shared PEFT adapter for placebo arm")
    p.add_argument("--cases", type=Path, help="JSONL cases for four-way")
    p.add_argument("--store", type=Path, default=ROOT / "store" / "wse" / "runs.sqlite")
    args = p.parse_args(argv)

    if (
        args.recipe == THETA_ROUNDTRIP
        and args.condition_on_description
        and args.user is None
        and args.description is None
    ):
        raise SystemExit("roundtrip with description conditioning needs --user or --description")
    if args.preferred_steps > 0 and (args.merged_shared is None or args.train_data is None):
        raise SystemExit("preferred-steps>0 needs --merged-shared and --train-data (or pass --preferred-steps 0)")

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    store = RunStore(args.store)
    run = store.start_run("theta_leaf", meta={"user": args.user, "theta_repo": args.theta_repo})
    try:
        patch = export_latent_recipe(
            work_dir=str(work),
            seed_adapter=str(args.seed_adapter),
            base_model=args.base_model,
            user=args.user,
            device=args.device,
            recipe=args.recipe,
            prescale=args.prescale,
            edit_lr=args.edit_lr,
            description=args.description,
            theta_repo=args.theta_repo,
            condition_on_description=args.condition_on_description,
            refine_steps=args.refine_steps,
            preferred_steps=args.preferred_steps,
            preferred_passes=args.preferred_passes,
            merged_shared=str(args.merged_shared) if args.merged_shared else None,
            train_data=str(args.train_data) if args.train_data else None,
        )
        payload = {
            "delta_lora": patch["delta_lora"],
            "energy": patch["energy"],
            "gate": patch["gate"],
            "accepted": patch["accepted"],
            "method": patch["method"],
        }
        meta_path = work / "theta_meta.json"
        if meta_path.is_file():
            payload["theta"] = json.loads(meta_path.read_text())
        store.add_result(run.id, subject=args.user or "rule", kind="theta_export", payload=payload)

        out: dict = {"run_id": run.id, "patch": payload}
        if args.cases and args.merged_shared and args.shared_adapter and patch["delta_lora"]:
            cases = [c for c in read_jsonl(args.cases) if args.user is None or c.get("user") == args.user]
            random_dir = work / "theta_random"
            if not random_dir.exists():
                write_matched_random_lora(template_adapter=patch["delta_lora"], out_dir=random_dir, seed=0)
            four = run_residual_candidate_four_way(
                base_model=args.base_model,
                shared_adapter=args.shared_adapter,
                residual_adapter=patch["delta_lora"],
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
