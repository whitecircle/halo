"""Modal GD baseline: score shared→user GD leaves vs residual energy + candidate.

Uses existing ``cw-stb-{shared,u1,u2}`` adapters (GD = continue-from-shared SFT).
For each user: personalization rates on ``test.jsonl`` + residual SVD energy of
Δ = merge(user) − merge(shared), and preferred rate of the residual candidate.

  modal run modal_gd_baseline.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "halo-gd-baseline"
LOCAL_ROOT = Path(__file__).resolve().parent
SHARED = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-shared-256"
U1 = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u1-320"
U2 = LOCAL_ROOT / "runs" / "adapters" / "cw-stb-u2-320"
CASES = LOCAL_ROOT / "data" / "test.jsonl"
SRC = LOCAL_ROOT / "src"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "gd_baseline_modal"

USERS = {
    "u1": U1,
    "u2": U2,
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "peft",
        "accelerate",
        "safetensors",
        "huggingface_hub",
        "datasets",
        "trl",
    )
    .run_commands("git clone --depth 1 https://github.com/FiveTechSoft/weights.git /opt/wsp-weights")
    .env({"WSP_WEIGHTS_ROOT": "/opt/wsp-weights"})
    .add_local_dir(str(SRC), remote_path="/pkg/src")
    .add_local_dir(str(SHARED), remote_path="/pkg/adapters/shared")
    .add_local_dir(str(U1), remote_path="/pkg/adapters/u1")
    .add_local_dir(str(U2), remote_path="/pkg/adapters/u2")
    .add_local_file(str(CASES), remote_path="/pkg/data/test.jsonl")
)

app = modal.App(APP_NAME, image=image)


def _summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {
        "n": len(rows),
        "preferred": sum(int(r["preferred"]) for r in rows) / n,
        "feasible": sum(int(r["feasible"]) for r in rows) / n,
        "mean_lora_score": sum(float(r["lora_score"]) for r in rows) / n,
        "invalid": sum(int(r.get("invalid", 0)) for r in rows) / n,
    }


@app.function(gpu="A10G", timeout=90 * 60, memory=32768)
def gd_baseline(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
    gate_rank: int = 16,
    min_kept: float = 0.70,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import summarize_four_way  # noqa: PLC0415
    from halo_pers.eval.inference import AdapterRunner  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.wsp.residual import export_residual_lora, write_matched_random_lora  # noqa: PLC0415

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    remote_users = {"u1": "/pkg/adapters/u1", "u2": "/pkg/adapters/u2"}
    out: dict = {"base_model": base_model, "users": {}, "residual_reference": {}}

    for user, adapter in remote_users.items():
        cases = [c for c in all_cases if c.get("user") == user]
        graded: dict[str, list] = {}

        # baseline / placebo / GD candidate on the base + PEFT
        arms = {
            "baseline": (base_model, None),
            "placebo": (base_model, "/pkg/adapters/shared"),
            "candidate": (base_model, adapter),
        }
        for arm, (model, ad) in arms.items():
            runner = AdapterRunner(model_name=model, adapter_path=ad)
            try:
                graded[arm] = list(runner.predict_cases(cases))
            finally:
                runner.close()

        # Residual extract of this GD leaf vs shared (apples-to-apples energy).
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
        gate = residual.get("gate") or {}
        energy = {
            "verdict": residual.get("verdict"),
            "kept_weighted": residual.get("kept_weighted"),
            "kept_weighted_at": residual.get("kept_weighted_at"),
            "delta_norm": residual.get("delta_norm"),
            "gate": gate,
        }

        # Residual candidate + matched random on merged shared (four-way complete).
        residual_dir = Path(residual["adapter_out"])
        merged = Path(residual["merged_shared"])
        random_dir = Path(f"/tmp/random_{user}_r{rank}")
        if not random_dir.exists():
            write_matched_random_lora(template_adapter=residual_dir, out_dir=random_dir, seed=0)

        residual_graded: dict[str, list] = {}
        for arm, (model, ad) in {
            "baseline": (base_model, None),
            "placebo": (base_model, "/pkg/adapters/shared"),
            "candidate": (str(merged), str(residual_dir)),
            "random": (str(merged), str(random_dir)),
        }.items():
            runner = AdapterRunner(model_name=model, adapter_path=ad)
            try:
                residual_graded[arm] = list(runner.predict_cases(cases))
            finally:
                runner.close()

        # GD four-way: random matched to the GD adapter shape on base.
        gd_random = Path(f"/tmp/gd_random_{user}")
        if not gd_random.exists():
            write_matched_random_lora(template_adapter=adapter, out_dir=gd_random, seed=0)
        runner = AdapterRunner(model_name=base_model, adapter_path=str(gd_random))
        try:
            graded["random"] = list(runner.predict_cases(cases))
        finally:
            runner.close()

        out["users"][user] = {
            "gd": {
                "adapter": adapter,
                "arms": {k: _summarize(v) for k, v in graded.items()},
                "four_way": summarize_four_way(graded),
            },
            "residual_of_gd_leaf": {
                "energy": energy,
                "arms": {k: _summarize(v) for k, v in residual_graded.items()},
                "four_way": summarize_four_way(residual_graded),
            },
        }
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
