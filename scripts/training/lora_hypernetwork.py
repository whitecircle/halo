"""CLI: train or run a LoRA hypernetwork."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from halo.entrypoints.response_scores import record_scores
from halo.entrypoints.run_store import RunStore
from halo.models.lora_factors import (
    DEFAULT_EDITOR_REPO,
    DEFAULT_HUB_TRAIN_STEPS,
    DEFAULT_LEAF_PATCH_STEPS,
    USER_RULES,
    leaf_patch_examples,
)
from halo.trainers.lora_edit import export_editor_lora, load_editor_checkpoint, train_editor, train_leaf_patch_editor

ROOT = Path(__file__).resolve().parents[2]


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
    p.add_argument("--cases", type=Path, help="JSONL of externally scored responses")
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

    editor = load_editor_checkpoint(editor_ckpt) if editor_ckpt else None
    store = RunStore(args.store)
    run = store.start_run("editor_leaf", meta={"user": args.user, "editor_repo": args.editor_repo})
    try:
        exported = export_editor_lora(
            work_dir=str(work),
            base_model=args.base_model,
            user=args.user,
            rule_type=None if args.user else args.rule_type,
            description=None if args.user else description,
            editor_repo=args.editor_repo,
            editor=editor,
        )
        gate = exported.get("gate") or {}
        patch = {
            "delta_lora": exported.get("adapter_out"),
            "energy": exported.get("energy"),
            "gate": gate,
            "accepted": gate.get("ok") is True,
            "method": "editor",
        }
        payload = patch
        meta_path = work / "editor_meta.json"
        if meta_path.is_file():
            payload["editor"] = json.loads(meta_path.read_text())
        store.add_result(run.id, subject=args.user or "rule", kind="editor_export", payload=payload)

        out: dict = {"run_id": run.id, "patch": payload}
        meta = {"editor": payload}
        if args.cases:
            meta["scores"] = record_scores(store, run.id, args.cases)
            out["scores"] = meta["scores"]
        store.finish_run(run.id, meta_update=meta)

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
