"""Theta LoRA leaf with preferred-loss GD polish — hard-holdout-v5 four-way.

Seeds from ``export/cw-stb-{u1,u2}-residual-r8`` on the Modal volume, encode/decode
through Theta-200M (packed), LAPE preference description ON, optional recon latent
refine, then preference SFT on the decoded residual (~320 steps, multi-pass Theta
re-encode). Writes ``export/cw-stb-{u}-theta``, then residual-style preferred-rate
arms.

  modal run modal_clean_shared_theta.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import debian_wsp_image, native_runs_volume

APP_NAME = "halo-clean-shared-theta"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
TRAIN_U1 = LOCAL_ROOT / "data" / "train_u1.jsonl"
TRAIN_U2 = LOCAL_ROOT / "data" / "train_u2.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

SHARED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean")
MERGED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean-merged")

# Match configs/cw-stb-u-leaf-halo-modal.yaml.
PREFERRED_STEPS = 320
PREFERRED_PASSES = 4
RECON_REFINE_STEPS = 50
# Clean full-stack: preference text into Theta AdaLN (Qwen3-Embedding LAPE).
CONDITION_ON_DESCRIPTION = True

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=(
        "datasets",
        "trl",
        "sentence-transformers",
        "wsl-theta==1.0.1",
        "diffusers>=0.30",
    ),
    local_files=(
        (CASES, "/pkg/data/test.jsonl"),
        (TRAIN_U1, "/pkg/data/train_u1.jsonl"),
        (TRAIN_U2, "/pkg/data/train_u2.jsonl"),
    ),
)

app = modal.App(APP_NAME, image=image)


def _theta_volume_dir(user: str) -> Path:
    return Path(f"/mnt/halo/export/cw-stb-{user}-theta")


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


@app.function(gpu="A10G", timeout=180 * 60, memory=32768, volumes={"/mnt/halo": volume})
def theta_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    theta_repo: str | None = None,
    preferred_steps: int = PREFERRED_STEPS,
    preferred_passes: int = PREFERRED_PASSES,
    refine_steps: int = RECON_REFINE_STEPS,
    condition_on_description: bool = CONDITION_ON_DESCRIPTION,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.tree.theta_lora import DEFAULT_THETA_REPO  # noqa: PLC0415
    from halo_pers.tree.update import THETA, LeafContext, update_leaf  # noqa: PLC0415

    repo = theta_repo or DEFAULT_THETA_REPO
    shared = SHARED_EXPORT
    if not (shared / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {shared}")
    if not (MERGED_EXPORT / "config.json").is_file():
        raise FileNotFoundError(f"missing merged shared at {MERGED_EXPORT}; run residual export first")

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    out: dict = {
        "base_model": base_model,
        "theta_repo": repo,
        "preferred_steps": preferred_steps,
        "preferred_passes": preferred_passes,
        "refine_steps": refine_steps,
        "condition_on_description": condition_on_description,
        "users": {},
        "blocker": None,
    }

    for user in ("u1", "u2"):
        residual_dir = Path(f"/mnt/halo/export/cw-stb-{user}-residual-r8")
        if not (residual_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(
                f"missing residual seed at {residual_dir}; Theta spike needs residual-r8 on volume"
            )
        train_path = Path(f"/pkg/data/train_{user}.jsonl")
        if not train_path.is_file():
            raise FileNotFoundError(f"missing preference train data at {train_path}")

        work = Path(f"/tmp/theta_{user}")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)

        patch = update_leaf(
            LeafContext(
                branch_path=("0",),
                parent_adapters=(str(shared),),
                task_batch=None,
                base_model=base_model,
                method=THETA,
                user_adapter=str(residual_dir),
                work_dir=str(work),
                user=user,
                theta_repo=repo,
                theta_device="cuda",
                theta_condition_on_description=condition_on_description,
                theta_refine_steps=refine_steps,
                theta_preferred_steps=preferred_steps,
                theta_preferred_passes=preferred_passes,
                theta_merged_shared=str(MERGED_EXPORT),
                theta_train_data=str(train_path),
            )
        )
        if not patch.accepted or not patch.delta_lora:
            raise RuntimeError(f"theta leaf refused for {user}: {patch.gate}")

        vol_theta = _theta_volume_dir(user)
        _copy_dir(Path(patch.delta_lora), vol_theta)
        meta = {
            "user": user,
            "adapter_out": str(vol_theta),
            "merged_shared": str(MERGED_EXPORT),
            "seed_adapter": str(residual_dir),
            "energy": patch.energy,
            "gate": patch.gate,
            "export": "export_theta_lora",
            "preferred_steps": preferred_steps,
            "preferred_passes": preferred_passes,
        }
        meta_path = work / "theta_meta.json"
        if meta_path.is_file():
            meta["theta"] = json.loads(meta_path.read_text())
        (vol_theta / "theta_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        cases = [c for c in all_cases if c.get("user") == user]
        four = run_residual_candidate_four_way(
            base_model=base_model,
            shared_adapter=shared,
            residual_adapter=vol_theta,
            merged_shared=MERGED_EXPORT,
            cases=cases,
            random_dir=Path(f"/tmp/theta_random_{user}"),
        )
        out["users"][user] = {
            "adapter_out": str(vol_theta),
            "merged_shared": str(MERGED_EXPORT),
            "seed_adapter": str(residual_dir),
            "energy": patch.energy,
            "gate": patch.gate,
            "theta": meta.get("theta"),
            "n_cases": len(cases),
            "arms": four["arms"],
            "four_way": four["four_way"],
        }

    volume.commit()
    return out


@app.local_entrypoint()
def main() -> None:
    for path in (CASES, TRAIN_U1, TRAIN_U2):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    result = theta_both.remote()
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)

    report_path = LOCAL_REPORT / "theta_four_way.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")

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
        theta_p = float(pref["candidate"])
        gd_p = gd_pref.get(user)
        res_p = res_pref.get(user)
        summary[user] = {
            "preferred": pref,
            "preferred_by_slice": (payload.get("four_way") or {}).get("preferred_by_slice", {}),
            "four_way": (payload.get("four_way") or {}).get("verdict"),
            "energy": payload.get("energy"),
            "gate": payload.get("gate"),
            "rel_frobenius_vs_seed": (payload.get("theta") or {}).get("rel_frobenius_vs_seed"),
            "rel_frobenius_vs_seed_raw": (payload.get("theta") or {}).get("rel_frobenius_vs_seed_raw"),
            "cosine_vs_seed": (payload.get("theta") or {}).get("cosine_vs_seed"),
            "cosine_vs_seed_raw": (payload.get("theta") or {}).get("cosine_vs_seed_raw"),
            "preferred_steps": (payload.get("theta") or {}).get("preferred_steps"),
            "preferred_passes": (payload.get("theta") or {}).get("preferred_passes"),
            "preferred_meta": (payload.get("theta") or {}).get("preferred"),
            "packing": (payload.get("theta") or {}).get("packing"),
            "gd_preferred": gd_p,
            "residual_preferred": res_p,
            "gd_minus_theta": (None if gd_p is None else gd_p - theta_p),
            "gap_vs_gd_ge_0_05": (None if gd_p is None else abs(gd_p - theta_p) >= 0.05),
        }

    summary_path = LOCAL_REPORT / "theta_four_way_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
