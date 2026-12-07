"""4-way preferred-rate eval on clean-shared adapters (GD baseline harness).

Arms: baseline (base only) / placebo (shared) / candidate (user leaf) / random.
Adapters from Modal volume ``halo-native-runs`` exports.

  modal run modal_clean_shared_four_way.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

APP_NAME = "halo-clean-shared-four-way"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "test.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

volume = modal.Volume.from_name("halo-native-runs", create_if_missing=True, version=2)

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


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/mnt/halo": volume})
def four_way(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import summarize_four_way  # noqa: PLC0415
    from halo_pers.eval.inference import AdapterRunner  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.wsp.residual import write_matched_random_lora  # noqa: PLC0415

    shared = Path("/mnt/halo/export/cw-stb-shared-clean")
    if not (shared / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {shared}")

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    out: dict = {"base_model": base_model, "users": {}}

    for user in ("u1", "u2"):
        adapter = Path(f"/mnt/halo/export/cw-stb-{user}-clean")
        if not (adapter / "adapter_config.json").is_file():
            raise FileNotFoundError(f"missing {user} export at {adapter}")
        cases = [c for c in all_cases if c.get("user") == user]
        graded: dict[str, list] = {}

        arms = {
            "baseline": (base_model, None),
            "placebo": (base_model, str(shared)),
            "candidate": (base_model, str(adapter)),
        }
        for arm, (model, ad) in arms.items():
            runner = AdapterRunner(model_name=model, adapter_path=ad)
            try:
                graded[arm] = list(runner.predict_cases(cases))
            finally:
                runner.close()

        gd_random = Path(f"/tmp/gd_random_{user}")
        if not gd_random.exists():
            write_matched_random_lora(template_adapter=str(adapter), out_dir=gd_random, seed=0)
        runner = AdapterRunner(model_name=base_model, adapter_path=str(gd_random))
        try:
            graded["random"] = list(runner.predict_cases(cases))
        finally:
            runner.close()

        out["users"][user] = {
            "adapter": str(adapter),
            "shared": str(shared),
            "n_cases": len(cases),
            "arms": {k: _summarize(v) for k, v in graded.items()},
            "four_way": summarize_four_way(graded),
        }

    return out


@app.local_entrypoint()
def main() -> None:
    if not CASES.exists():
        raise SystemExit(f"missing {CASES}")
    result = four_way.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report_path = LOCAL_REPORT / "four_way.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        u: {
            "preferred": {
                arm: result["users"][u]["arms"][arm]["preferred"]
                for arm in ("baseline", "placebo", "candidate", "random")
            },
            "four_way": result["users"][u]["four_way"],
        }
        for u in result["users"]
    }
    (LOCAL_REPORT / "four_way_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
