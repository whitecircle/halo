"""Editor leaf four-way on hard-holdout-v5 (LeafPatch attn+MLP residual distill).

Trains a joint ``LeafPatchHypernetwork`` (q/k/v/o + gate/up/down, all 28 layers)
on ``cw-stb-{u1,u2}-residual-r8``, writes ``export/cw-stb-{u1,u2}-editor`` on the
Modal volume, then preferred-rate arms baseline / placebo(shared) /
candidate(merged+editor) / matched-random — same residual-style slot as
``modal_clean_shared_residual.py``. Hub four-slot editors stay attn-only; this
path is the MLP-capable LeafPatch distill.

  modal run modal_clean_shared_editor.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import debian_wsp_image, native_runs_volume

APP_NAME = "halo-clean-shared-editor"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

SHARED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean")
MERGED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean-merged")

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=("datasets", "trl", "sentence-transformers"),
    local_files=((CASES, "/pkg/data/test.jsonl"),),
)

app = modal.App(APP_NAME, image=image)


def _editor_volume_dir(user: str) -> Path:
    return Path(f"/mnt/halo/export/cw-stb-{user}-editor")


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/mnt/halo": volume})
def editor_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    distill_steps: int | None = None,
    distill_rank: int = 8,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.tree.editor import (  # noqa: PLC0415
        DEFAULT_LEAF_PATCH_STEPS,
        LEAF_PATCH_KIND,
        leaf_patch_examples,
        train_leaf_patch_editor,
    )
    from halo_pers.tree.update import EDITOR, LeafContext, update_leaf  # noqa: PLC0415

    steps = DEFAULT_LEAF_PATCH_STEPS if distill_steps is None else distill_steps
    shared = SHARED_EXPORT
    if not (shared / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {shared}")
    if not (MERGED_EXPORT / "config.json").is_file():
        raise FileNotFoundError(f"missing merged shared at {MERGED_EXPORT}; run residual export first")

    residual_targets: dict[str, Path] = {}
    for user in ("u1", "u2"):
        residual_dir = Path(f"/mnt/halo/export/cw-stb-{user}-residual-r8")
        if not (residual_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"missing residual target at {residual_dir}")
        residual_targets[user] = residual_dir
    examples = leaf_patch_examples(residual_targets)

    work_root = Path("/tmp/editor_leaf_patch")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    train_report = train_leaf_patch_editor(
        examples=examples,
        out_ckpt=work_root / "leaf_patch.pt",
        steps=steps,
        rank=distill_rank,
        device="cuda",
    )
    editor_ckpt = str(work_root / "leaf_patch.pt")

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    out: dict = {
        "base_model": base_model,
        "editor_kind": LEAF_PATCH_KIND,
        "coverage": "attn_mlp_7",
        "distill_steps": steps,
        "distill_rank": distill_rank,
        "train": train_report,
        "users": {},
    }

    for user in ("u1", "u2"):
        work = work_root / user
        work.mkdir(parents=True)

        patch = update_leaf(
            LeafContext(
                branch_path=("0",),
                parent_adapters=(str(shared),),
                task_batch=None,
                base_model=base_model,
                method=EDITOR,
                work_dir=str(work),
                user=user,
                editor_ckpt=editor_ckpt,
            )
        )
        if not patch.accepted or not patch.delta_lora:
            raise RuntimeError(f"editor leaf refused for {user}: {patch.gate}")

        vol_editor = _editor_volume_dir(user)
        _copy_dir(Path(patch.delta_lora), vol_editor)
        meta = {
            "user": user,
            "adapter_out": str(vol_editor),
            "merged_shared": str(MERGED_EXPORT),
            "energy": patch.energy,
            "gate": patch.gate,
            "train": train_report,
            "export": "export_editor_lora",
            "editor_kind": LEAF_PATCH_KIND,
        }
        (vol_editor / "editor_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        cases = [c for c in all_cases if c.get("user") == user]
        four = run_residual_candidate_four_way(
            base_model=base_model,
            shared_adapter=shared,
            residual_adapter=vol_editor,
            merged_shared=MERGED_EXPORT,
            cases=cases,
            random_dir=Path(f"/tmp/editor_random_{user}"),
        )
        out["users"][user] = {
            "adapter_out": str(vol_editor),
            "merged_shared": str(MERGED_EXPORT),
            "energy": patch.energy,
            "gate": patch.gate,
            "train": train_report,
            "n_cases": len(cases),
            "arms": four["arms"],
            "four_way": four["four_way"],
        }

    volume.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    if not CASES.exists():
        raise SystemExit(f"missing {CASES}")
    result = editor_both.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)

    report_path = LOCAL_REPORT / "editor_four_way.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")

    # GD preferred from the locked v5 four_way_summary on disk when present.
    gd_summary_path = LOCAL_REPORT / "four_way_summary.json"
    gd_pref: dict[str, float] = {}
    if gd_summary_path.is_file():
        gd = json.loads(gd_summary_path.read_text())
        for user, payload in gd.items():
            gd_pref[user] = float((payload.get("preferred") or {}).get("candidate") or 0.0)

    residual_summary_path = LOCAL_REPORT / "residual_four_way_summary.json"
    res_pref: dict[str, float] = {}
    if residual_summary_path.is_file():
        res = json.loads(residual_summary_path.read_text())
        for user, payload in res.items():
            res_pref[user] = float((payload.get("preferred") or {}).get("candidate") or 0.0)

    summary = {}
    for user, payload in result["users"].items():
        pref = {arm: payload["arms"][arm]["preferred"] for arm in ("baseline", "placebo", "candidate", "random")}
        editor_p = float(pref["candidate"])
        placebo_p = float(pref["placebo"])
        gd_p = gd_pref.get(user)
        res_p = res_pref.get(user)
        summary[user] = {
            "preferred": pref,
            "preferred_by_slice": (payload.get("four_way") or {}).get("preferred_by_slice", {}),
            "four_way": (payload.get("four_way") or {}).get("verdict"),
            "energy": payload.get("energy"),
            "gate": payload.get("gate"),
            "train_final_loss": (result.get("train") or {}).get("final_loss"),
            "editor_kind": result.get("editor_kind"),
            "coverage": result.get("coverage"),
            "n_modules": (result.get("train") or {}).get("n_modules"),
            "modules": (result.get("train") or {}).get("modules"),
            "gd_preferred": gd_p,
            "residual_preferred": res_p,
            "gd_minus_editor": (None if gd_p is None else gd_p - editor_p),
            "editor_minus_placebo": editor_p - placebo_p,
            "gap_vs_gd_ge_0_05": (None if gd_p is None else abs(gd_p - editor_p) >= 0.05),
            "within_0_02_of_placebo": abs(editor_p - placebo_p) <= 0.02,
        }

    summary_path = LOCAL_REPORT / "editor_four_way_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
