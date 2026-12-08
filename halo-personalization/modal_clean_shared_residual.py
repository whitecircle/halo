"""Residual energy gate + residual-candidate four-way on clean-shared adapters.

Reads ``cw-stb-{shared,u1,u2}-clean`` from Modal volume ``halo-native-runs``.
For each user: Δ = merge(user) − merge(shared) → residual LoRA, energy gate, then
preferred-rate arms baseline / placebo(shared) / candidate(merged+residual) /
random matched via ``run_residual_candidate_four_way``.

Reuses volume residual exports under ``export/cw-stb-{user}-residual-r{rank}`` and
``export/cw-stb-shared-clean-merged`` when present; otherwise exports and commits them.

  modal run modal_clean_shared_residual.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import debian_wsp_image, native_runs_volume

APP_NAME = "halo-clean-shared-residual"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

SHARED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean")
MERGED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean-merged")

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=("datasets", "trl"),
    local_files=((CASES, "/pkg/data/test.jsonl"),),
)

app = modal.App(APP_NAME, image=image)


def _residual_volume_dir(user: str, rank: int) -> Path:
    return Path(f"/mnt/halo/export/cw-stb-{user}-residual-r{rank}")


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _ensure_residual(
    *,
    base_model: str,
    shared: Path,
    user_dir: Path,
    user: str,
    rank: int,
    gate_rank: int,
    min_kept: float,
    export_residual_lora,
    residual_gate_fields,
) -> dict:
    """Return residual_gate_fields payload with adapter_out + merged_shared paths."""
    vol_residual = _residual_volume_dir(user, rank)
    meta_path = vol_residual / "residual_meta.json"
    if (
        (vol_residual / "adapter_config.json").is_file()
        and (MERGED_EXPORT / "config.json").is_file()
        and meta_path.is_file()
    ):
        meta = json.loads(meta_path.read_text())
        fields = residual_gate_fields(meta)
        fields["adapter_out"] = str(vol_residual)
        fields["merged_shared"] = str(MERGED_EXPORT)
        fields["reused_volume_export"] = True
        return fields

    payload = export_residual_lora(
        base_model=base_model,
        shared_adapter=str(shared),
        user_adapter=str(user_dir),
        work_dir=f"/tmp/residual_{user}",
        rank=rank,
        wsp_root=Path("/opt/wsp-weights"),
        min_kept_at=min_kept,
        gate_rank=gate_rank,
    )
    residual_dir = Path(payload["adapter_out"])
    merged_dir = Path(payload["merged_shared"])
    _copy_dir(residual_dir, vol_residual)
    if not (MERGED_EXPORT / "config.json").is_file():
        _copy_dir(merged_dir, MERGED_EXPORT)
    meta = {**payload, "adapter_out": str(vol_residual), "merged_shared": str(MERGED_EXPORT)}
    (vol_residual / "residual_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    fields = residual_gate_fields(meta)
    fields["adapter_out"] = str(vol_residual)
    fields["merged_shared"] = str(MERGED_EXPORT)
    fields["reused_volume_export"] = False
    return fields


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/mnt/halo": volume})
def residual_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.wsp.residual import (  # noqa: PLC0415
        export_residual_lora,
        residual_gate_fields,
    )

    shared = SHARED_EXPORT
    if not (shared / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {shared}")

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    out: dict = {"base_model": base_model, "users": {}}

    for user in ("u1", "u2"):
        user_dir = Path(f"/mnt/halo/export/cw-stb-{user}-clean")
        if not (user_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"missing {user} export at {user_dir}")

        energy = _ensure_residual(
            base_model=base_model,
            shared=shared,
            user_dir=user_dir,
            user=user,
            rank=rank,
            gate_rank=gate_rank,
            min_kept=min_kept,
            export_residual_lora=export_residual_lora,
            residual_gate_fields=residual_gate_fields,
        )
        cases = [c for c in all_cases if c.get("user") == user]
        four = run_residual_candidate_four_way(
            base_model=base_model,
            shared_adapter=shared,
            residual_adapter=energy["adapter_out"],
            merged_shared=energy["merged_shared"],
            cases=cases,
            random_dir=Path(f"/tmp/residual_random_{user}_r{rank}"),
        )
        out["users"][user] = {
            **energy,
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
    result = residual_both.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)

    gate_only = {
        "users": {
            u: {
                k: result["users"][u][k]
                for k in (
                    "verdict",
                    "kept_weighted",
                    "kept_weighted_at",
                    "delta_norm",
                    "gate",
                    "energy",
                    "adapter_out",
                    "rank",
                    "merged_shared",
                    "reused_volume_export",
                )
                if k in result["users"][u]
            }
            for u in result["users"]
        }
    }
    gate_path = LOCAL_REPORT / "residual_gate.json"
    gate_path.write_text(json.dumps(gate_only, indent=2) + "\n")

    four_path = LOCAL_REPORT / "residual_four_way.json"
    four_path.write_text(json.dumps(result, indent=2) + "\n")

    summary = {
        u: {
            "gate": result["users"][u].get("gate"),
            "kept_at_16": (result["users"][u].get("kept_weighted_at") or {}).get("16"),
            "reused_volume_export": result["users"][u].get("reused_volume_export"),
            "preferred": {
                arm: result["users"][u]["arms"][arm]["preferred"]
                for arm in ("baseline", "placebo", "candidate", "random")
            },
            "preferred_by_slice": (result["users"][u].get("four_way") or {}).get("preferred_by_slice", {}),
            "four_way": result["users"][u]["four_way"]["verdict"],
        }
        for u in result["users"]
    }
    summary_path = LOCAL_REPORT / "residual_four_way_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    for user, payload in result["users"].items():
        cases = payload.get("cases") or {}
        if cases:
            cases_path = LOCAL_REPORT / f"residual_four_way_cases_{user}.json"
            cases_path.write_text(json.dumps(cases, indent=2) + "\n")
            sys.stdout.write(f"wrote {cases_path}\n")

    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {gate_path}\n")
    sys.stdout.write(f"wrote {four_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
