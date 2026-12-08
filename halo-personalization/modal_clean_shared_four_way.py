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
from modal_support import debian_wsp_image, native_runs_volume

APP_NAME = "halo-clean-shared-four-way"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=("datasets", "trl"),
    local_files=((CASES, "/pkg/data/test.jsonl"),),
)

app = modal.App(APP_NAME, image=image)


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, volumes={"/mnt/halo": volume})
def four_way(
    base_model: str = "Qwen/Qwen3-0.6B",
    rank: int = 8,
) -> dict:
    del rank  # reserved for residual-matched random shape in sibling jobs
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_leaf_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415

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
        result = run_leaf_four_way(
            base_model=base_model,
            shared_adapter=shared,
            leaf_adapter=adapter,
            cases=cases,
            random_dir=Path(f"/tmp/gd_random_{user}"),
        )
        out["users"][user] = {
            "adapter": str(adapter),
            "shared": str(shared),
            "n_cases": len(cases),
            **result,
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
            "preferred_by_slice": result["users"][u]["four_way"].get("preferred_by_slice", {}),
            "four_way": result["users"][u]["four_way"],
        }
        for u in result["users"]
    }
    (LOCAL_REPORT / "four_way_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for user, payload in result["users"].items():
        cases = payload.get("cases") or {}
        if cases:
            cases_path = LOCAL_REPORT / f"four_way_cases_{user}.json"
            cases_path.write_text(json.dumps(cases, indent=2) + "\n")
            sys.stdout.write(f"wrote {cases_path}\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
