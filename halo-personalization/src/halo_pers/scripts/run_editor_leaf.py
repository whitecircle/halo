"""CLI: small HF LoRA hypernetwork → editor leaf AdapterPatch (+ optional four-way)."""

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
from halo_pers.tree.editor import (  # noqa: E402
    DEFAULT_EDITOR_REPO,
    DEFAULT_HUB_TRAIN_STEPS,
    DEFAULT_LEAF_PATCH_STEPS,
    USER_RULES,
    leaf_patch_examples,
    train_editor,
    train_leaf_patch_editor,
)
from halo_pers.tree.update import EDITOR, LeafContext, update_leaf  # noqa: E402
from halo_pers.wsp.residual import write_matched_random_lora  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--user", choices=("u1", "u2"))
    p.add_argument("--description")
    p.add_argument("--rule-type", default="Persona")
    p.add_argument("--rule-weight", type=float, default=0.9)
    p.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--editor-repo", default=DEFAULT_EDITOR_REPO)
    p.add_argument("--editor-ckpt", help="Optional fine-tuned local checkpoint")
    p.add_argument("--train-target-adapter", type=Path, help="Fine-tune Hub editor onto this PEFT dir first")
    p.add_argument(
        "--leaf-patch-target",
        type=Path,
        action="append",
        default=None,
        help="Residual/GD adapter dir for leaf-patch distill (repeatable; pairs with --user or USER_RULES order)",
    )
    p.add_argument(
        "--train-steps",
        type=int,
        default=None,
        help=(
            "Distill steps "
            f"(default: {DEFAULT_LEAF_PATCH_STEPS} for --leaf-patch-target, "
            f"{DEFAULT_HUB_TRAIN_STEPS} for Hub --train-target-adapter)"
        ),
    )
    p.add_argument("--leaf-patch-rank", type=int, default=8)
    p.add_argument("--merged-shared", type=Path, help="Merged shared weights for residual-style four-way")
    p.add_argument("--shared-adapter", type=Path, help="Shared PEFT adapter for placebo arm")
    p.add_argument("--cases", type=Path, help="JSONL cases for four-way")
    p.add_argument("--store", type=Path, default=ROOT / "store" / "wse" / "runs.sqlite")
    args = p.parse_args(argv)

    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    description = args.description
    if description is None and args.user is not None:
        description = USER_RULES[args.user]["description"]

    editor_ckpt = args.editor_ckpt
    if args.leaf_patch_target:
        users = ("u1", "u2") if args.user is None else (args.user,)
        if len(args.leaf_patch_target) == 1 and len(users) == 1:
            target_by_user = {users[0]: args.leaf_patch_target[0]}
        elif len(args.leaf_patch_target) == len(users):
            target_by_user = dict(zip(users, args.leaf_patch_target, strict=True))
        else:
            raise SystemExit("--leaf-patch-target count must match users (1 with --user, or 2 for both)")
        examples = leaf_patch_examples(target_by_user, users=users)
        train_out = work / "leaf_patch.pt"
        train_report = train_leaf_patch_editor(
            examples=examples,
            out_ckpt=train_out,
            steps=DEFAULT_LEAF_PATCH_STEPS if args.train_steps is None else args.train_steps,
            rank=args.leaf_patch_rank,
        )
        (work / "editor_train.json").write_text(json.dumps(train_report, indent=2) + "\n")
        editor_ckpt = str(train_out)
        if args.user is None and description is None:
            raise SystemExit("leaf-patch train done; pass --user (or --description) to export a leaf")
    elif args.train_target_adapter:
        train_out = work / "editor_finetune.pt"
        train_report = train_editor(
            target_adapter=args.train_target_adapter,
            description=description or "",
            rule_type=args.rule_type,
            rule_weight=args.rule_weight,
            out_ckpt=train_out,
            steps=DEFAULT_HUB_TRAIN_STEPS if args.train_steps is None else args.train_steps,
        )
        (work / "editor_train.json").write_text(json.dumps(train_report, indent=2) + "\n")
        editor_ckpt = str(train_out)

    ctx = LeafContext(
        branch_path=("0",),
        parent_adapters=(str(args.shared_adapter) if args.shared_adapter else "shared",),
        task_batch=str(args.cases) if args.cases else None,
        base_model=args.base_model,
        method=EDITOR,
        work_dir=str(work),
        user=args.user,
        editor_rule_type=None if args.user else args.rule_type,
        editor_description=None if args.user else description,
        editor_repo=args.editor_repo,
        editor_ckpt=editor_ckpt,
    )
    store = RunStore(args.store)
    run = store.start_run("editor_leaf", meta={"user": args.user, "editor_repo": args.editor_repo})
    try:
        patch = update_leaf(ctx)
        payload = {
            "delta_lora": patch.delta_lora,
            "energy": patch.energy,
            "gate": patch.gate,
            "accepted": patch.accepted,
            "method": patch.method,
        }
        meta_path = work / "editor_meta.json"
        if meta_path.is_file():
            payload["editor"] = json.loads(meta_path.read_text())
        store.add_result(run.id, subject=args.user or "rule", kind="editor_export", payload=payload)

        out: dict = {"run_id": run.id, "patch": payload}
        if args.cases and args.merged_shared and args.shared_adapter and patch.delta_lora:
            cases = [c for c in read_jsonl(args.cases) if args.user is None or c.get("user") == args.user]
            random_dir = work / "editor_random"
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
            store.finish_run(run.id, meta_update={"editor": payload})

        (work / "editor_leaf_report.json").write_text(json.dumps(out, indent=2) + "\n")
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
    except Exception:
        store.finish_run(run.id, status="failed")
        raise
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
