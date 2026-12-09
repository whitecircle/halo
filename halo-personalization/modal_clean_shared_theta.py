"""Theta latent-edit leaf — hard-holdout-v5 four-way.

Seeds from ``export/cw-stb-{u1,u2}-residual-r8`` on the Modal volume. Encodes
``K · seed`` (packed, Qwen3-Embedding-8B LAPE via Nebius, no description) and runs
Adam on the latents against the GD leaf's preference SFT loss with
``w = seed + (dec(z) − dec(z0)) / K``. Also writes a 0-step leaf, which must equal the
seed. Writes ``export/cw-stb-{u}-theta``, then residual-style preferred-rate arms.

  modal run --detach modal_clean_shared_theta.py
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
VOLUME_REPORT = Path("/mnt/halo/export/theta_four_way.json")

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=(
        "datasets",
        "openai",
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


@app.function(
    gpu="A100-80GB",
    timeout=180 * 60,
    memory=65536,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_local_environ(["NEBIUS_API_KEY"])],
)
def theta_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    edit_steps: int | None = None,
    edit_lr: float | None = None,
    prescale: float | None = None,
) -> dict:
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415
    from halo_pers.tree.theta_edit import DEFAULT_EDIT_LR, DEFAULT_EDIT_STEPS, DEFAULT_PRESCALE  # noqa: PLC0415
    from halo_pers.tree.update import THETA, THETA_LATENT_EDIT, LeafContext, update_leaf  # noqa: PLC0415

    steps = DEFAULT_EDIT_STEPS if edit_steps is None else edit_steps
    lr = DEFAULT_EDIT_LR if edit_lr is None else edit_lr
    scale = DEFAULT_PRESCALE if prescale is None else prescale
    if not (SHARED_EXPORT / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing shared export at {SHARED_EXPORT}")
    if not (MERGED_EXPORT / "config.json").is_file():
        raise FileNotFoundError(f"missing merged shared at {MERGED_EXPORT}; run residual export first")

    all_cases = read_jsonl("/pkg/data/test.jsonl")
    out: dict = {
        "base_model": base_model,
        "recipe": THETA_LATENT_EDIT,
        "edit_steps": steps,
        "edit_lr": lr,
        "prescale": scale,
        "users": {},
    }

    def leaf(user: str, residual_dir: Path, train_path: Path, work: Path, n_steps: int) -> tuple:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        patch = update_leaf(
            LeafContext(
                branch_path=("0",),
                parent_adapters=(str(SHARED_EXPORT),),
                task_batch=None,
                base_model=base_model,
                method=THETA,
                user_adapter=str(residual_dir),
                work_dir=str(work),
                user=user,
                theta_device="cuda",
                theta_recipe=THETA_LATENT_EDIT,
                theta_prescale=scale,
                theta_edit_lr=lr,
                theta_preferred_steps=n_steps,
                theta_merged_shared=str(MERGED_EXPORT),
                theta_train_data=str(train_path),
            )
        )
        if not patch.accepted or not patch.delta_lora:
            raise RuntimeError(f"theta leaf refused for {user}: {patch.gate}")
        return patch, json.loads((work / "theta_meta.json").read_text())

    for user in ("u1", "u2"):
        residual_dir = Path(f"/mnt/halo/export/cw-stb-{user}-residual-r8")
        if not (residual_dir / "adapter_model.safetensors").is_file():
            raise FileNotFoundError(f"missing residual seed at {residual_dir}")
        train_path = Path(f"/pkg/data/train_{user}.jsonl")

        _, zero_meta = leaf(user, residual_dir, train_path, Path(f"/tmp/theta0_{user}"), 0)
        if not zero_meta["equals_seed"]:
            raise RuntimeError(
                f"0-step latent edit differs from the seed for {user} "
                f"(max |Δ| {zero_meta['max_abs_diff_vs_seed']:.3e}); Theta decode is not deterministic here"
            )
        patch, meta = leaf(user, residual_dir, train_path, Path(f"/tmp/theta_{user}"), steps)

        vol_theta = _theta_volume_dir(user)
        _copy_dir(Path(patch.delta_lora), vol_theta)
        (vol_theta / "theta_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

        cases = [c for c in all_cases if c.get("user") == user]
        four = run_residual_candidate_four_way(
            base_model=base_model,
            shared_adapter=SHARED_EXPORT,
            residual_adapter=vol_theta,
            merged_shared=MERGED_EXPORT,
            cases=cases,
            random_dir=Path(f"/tmp/theta_random_{user}"),
        )
        out["users"][user] = {
            "adapter_out": str(vol_theta),
            "seed_adapter": str(residual_dir),
            "zero_step": {
                "equals_seed": zero_meta["equals_seed"],
                "max_abs_diff_vs_seed": zero_meta["max_abs_diff_vs_seed"],
            },
            "theta": meta,
            "n_cases": len(cases),
            "arms": four["arms"],
            "four_way": four["four_way"],
        }

    # A detached run outlives its client, so keep the result where it can be fetched later.
    VOLUME_REPORT.write_text(json.dumps(out, indent=2) + "\n")
    volume.commit()
    return out


def _preferred(path: Path) -> dict[str, float]:
    if not path.is_file():
        return {}
    return {
        user: float((payload.get("preferred") or {}).get("candidate") or 0.0)
        for user, payload in json.loads(path.read_text()).items()
    }


@app.local_entrypoint()
def main(
    edit_steps: int | None = None,
    edit_lr: float | None = None,
    prescale: float | None = None,
    from_volume: bool = False,
) -> None:
    """Run both users, or with ``--from-volume`` summarize the last run's report from the volume."""
    for path in (CASES, TRAIN_U1, TRAIN_U2):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    if from_volume:
        report = VOLUME_REPORT.relative_to("/mnt/halo")
        result = json.loads(b"".join(volume.read_file(str(report))))
    else:
        result = theta_both.remote(edit_steps=edit_steps, edit_lr=edit_lr, prescale=prescale)
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    report_path = LOCAL_REPORT / "theta_four_way.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")

    gd_pref = _preferred(LOCAL_REPORT / "four_way_summary.json")
    res_pref = _preferred(LOCAL_REPORT / "residual_four_way_summary.json")
    summary = {}
    for user, payload in result["users"].items():
        pref = {arm: payload["arms"][arm]["preferred"] for arm in ("baseline", "placebo", "candidate", "random")}
        theta = payload["theta"]
        theta_p = float(pref["candidate"])
        gd_p = gd_pref.get(user)
        log = theta["loss_log"]
        summary[user] = {
            "preferred": pref,
            "preferred_by_slice": (payload.get("four_way") or {}).get("preferred_by_slice", {}),
            "four_way": (payload.get("four_way") or {}).get("verdict"),
            "zero_step": payload["zero_step"],
            "reconstruction": theta["reconstruction"],
            "similarity_vs_seed": theta["similarity_vs_seed"],
            "loss_first": log[0] if log else None,
            "loss_last": log[-1] if log else None,
            "energy": theta["energy"],
            "gd_preferred": gd_p,
            "residual_preferred": res_pref.get(user),
            "gd_minus_theta": None if gd_p is None else gd_p - theta_p,
        }

    summary_path = LOCAL_REPORT / "theta_four_way_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
