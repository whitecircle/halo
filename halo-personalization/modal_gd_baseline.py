"""Modal GD baseline: score shared→user GD leaves vs residual energy + candidate.

Uses existing ``cw-stb-{shared,u1,u2}`` adapters (GD = continue-from-shared SFT).
For each user: personalization rates on ``test.jsonl`` + residual SVD energy of
Δ = merge(user) − merge(shared), and preferred rate of the residual candidate.

Prefer the clean-shared path (``modal_clean_shared_*.py``) for new runs; this job
keeps the combined GD + residual-of-GD four-way on local ``runs/adapters`` exports.

  modal run modal_gd_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal
from modal_support import debian_wsp_image

APP_NAME = "halo-gd-baseline"
LOCAL_ROOT = Path(__file__).resolve().parent
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
U1 = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u1-320"
U2 = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u2-320"
CASES = LOCAL_ROOT / "data" / "test.jsonl"
SRC = LOCAL_ROOT / "src"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "gd_baseline_modal"

image = debian_wsp_image(
    src=SRC,
    extra_pip=("datasets", "trl"),
    local_dirs=(
        (SHARED, "/pkg/adapters/shared"),
        (U1, "/pkg/adapters/u1"),
        (U2, "/pkg/adapters/u2"),
    ),
    local_files=((CASES, "/pkg/data/test.jsonl"),),
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=90 * 60, memory=32768)
def gd_baseline(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import (  # noqa: PLC0415
        grade_arms,
        run_leaf_four_way,
        summarize_arm,
        summarize_four_way,
    )
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.wsp.residual import (  # noqa: PLC0415
        export_residual_lora,
        residual_gate_fields,
        write_matched_random_lora,
    )

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    remote_users = {"u1": "/pkg/adapters/u1", "u2": "/pkg/adapters/u2"}
    out: dict = {"base_model": base_model, "users": {}, "residual_reference": {}}

    for user, adapter in remote_users.items():
        cases = [c for c in all_cases if c.get("user") == user]
        gd = run_leaf_four_way(
            base_model=base_model,
            shared_adapter="/pkg/adapters/shared",
            leaf_adapter=adapter,
            cases=cases,
            random_dir=Path(f"/tmp/gd_random_{user}"),
        )

        residual = export_residual_lora(
            base_model=base_model,
            shared_adapter="/pkg/adapters/shared",
            user_adapter=adapter,
            work_dir=f"/tmp/residual_{user}",
            rank=rank,
            wsp_root=Path("/opt/wsp-weights"),
            min_kept_at=min_kept,
            gate_rank=gate_rank,
        )
        energy = residual_gate_fields(residual)
        residual_dir = Path(residual["adapter_out"])
        merged = Path(residual["merged_shared"])
        random_dir = Path(f"/tmp/random_{user}_r{rank}")
        if not random_dir.exists():
            write_matched_random_lora(template_adapter=residual_dir, out_dir=random_dir, seed=0)

        residual_graded = grade_arms(
            cases=cases,
            arms={
                "baseline": (base_model, None),
                "placebo": (base_model, "/pkg/adapters/shared"),
                "candidate": (str(merged), str(residual_dir)),
                "random": (str(merged), str(random_dir)),
            },
        )

        out["users"][user] = {
            "gd": {
                "adapter": adapter,
                **gd,
            },
            "residual_of_gd_leaf": {
                "energy": energy,
                "arms": {k: summarize_arm(k, v) for k, v in residual_graded.items()},
                "four_way": summarize_four_way(residual_graded),
            },
        }
        gate = energy.get("gate") or {}
        out["residual_reference"][user] = {
            "kept_at_16": (energy.get("kept_weighted_at") or {}).get("16"),
            "gate_ok": bool(gate.get("ok")),
            "verdict": energy.get("verdict"),
        }

    return out


@app.local_entrypoint()
def main() -> None:
    for path in (SHARED, U1, U2, CASES):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    result = gd_baseline.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report_path = LOCAL_REPORT / "report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        "residual_reference": result.get("residual_reference"),
        "per_user": {
            u: {
                "gd_preferred": result["users"][u]["gd"]["arms"]["candidate"]["preferred"],
                "gd_vs_placebo": result["users"][u]["gd"]["four_way"]["verdict"],
                "residual_preferred": result["users"][u]["residual_of_gd_leaf"]["arms"]["candidate"]["preferred"],
                "residual_energy": result["users"][u]["residual_of_gd_leaf"]["energy"],
            }
            for u in result["users"]
        },
    }
    (LOCAL_REPORT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
