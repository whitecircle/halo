"""Theta latent-edit leaf — hard-holdout-v5 four-way.

Seeds from ``export/cw-stb-{u1,u2}-residual-r8`` on the Modal volume. Encodes
``K · seed`` (packed, Qwen3-Embedding-8B LAPE via Nebius, no description) and runs
Adam on the latents against the GD leaf's preference SFT loss with
``w = seed + (dec(z) − dec(z0)) / K``. Also writes a 0-step leaf, which must equal the
seed. Writes ``export/cw-stb-{u}-theta``, then residual-style preferred-rate arms.

  modal run --detach modal_clean_shared_theta.py

A client that is suspended (a paused VM) gets the run cancelled even when detached; then
deploy and spawn ``theta_both``, and summarize with ``--from-volume`` when it is done:

  modal deploy modal_clean_shared_theta.py
  python -c "import modal; modal.Function.from_name('halo-clean-shared-theta', 'theta_both').spawn()"
  modal run modal_clean_shared_theta.py --from-volume
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import (
    EXPORT_ROOT,
    MERGED_EXPORT,
    SHARED_EXPORT,
    attach_halo_completion_labels,
    debian_wsp_image,
    native_runs_volume,
    residual_seed_dir,
)

APP_NAME = "halo-clean-shared-theta"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
TRAIN_U1 = LOCAL_ROOT / "data" / "train_u1.jsonl"
TRAIN_U2 = LOCAL_ROOT / "data" / "train_u2.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

VOLUME_REPORT = EXPORT_ROOT / "theta_four_way.json"

volume = native_runs_volume()

image = attach_halo_completion_labels(
    debian_wsp_image(
        src=SRC,
        extra_env={"PYTHONPATH": "/pkg/src:/pkg"},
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
    ),
    repo_root=LOCAL_ROOT.parent,
)

app = modal.App(APP_NAME, image=image)


def _theta_volume_dir(user: str, tag: str) -> Path:
    return EXPORT_ROOT / f"cw-stb-{user}-theta{'-' + tag if tag else ''}"


def _volume_report(tag: str) -> Path:
    return VOLUME_REPORT.with_name(f"{VOLUME_REPORT.stem}{'-' + tag if tag else ''}.json")


def _effective_tag(tag: str, gd_matched_loss: bool) -> str:
    return tag or ("gd-matched" if gd_matched_loss else "")


def _stored_gd_matched(meta: dict) -> bool:
    """Older leaves omit ``train_on_completions_only``; treat that as the default (full-sequence) loss."""
    return bool(meta.get("train_on_completions_only"))


def _copy_dir(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


@app.function(
    gpu="A100-80GB",
    timeout=90 * 60,
    retries=2,
    memory=65536,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_local_environ(["NEBIUS_API_KEY"])],
)
def theta_leaf(
    user: str,
    base_model: str,
    steps: int,
    lr: float,
    scale: float,
    tag: str,
    gd_matched_loss: bool = False,
) -> dict:
    """0-step check plus the latent-edit leaf for one user; reuses a finished leaf with the same knobs."""
    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/pkg/src")
    from halo_pers.tree.update import (  # noqa: PLC0415
        THETA,
        THETA_LATENT_EDIT,
        THETA_LATENT_EDIT_GD_MATCHED,
        LeafContext,
        update_leaf,
    )

    vol_theta = _theta_volume_dir(user, tag)
    meta_path = vol_theta / "theta_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if "zero_step" in meta and (
            meta["steps"],
            meta["lr"],
            meta["prescale"],
            _stored_gd_matched(meta),
        ) == (steps, lr, scale, gd_matched_loss):
            return meta
    residual_dir = residual_seed_dir(user)
    if not (residual_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"missing residual seed at {residual_dir}")
    if not (MERGED_EXPORT / "config.json").is_file():
        raise FileNotFoundError(f"missing merged shared at {MERGED_EXPORT}; run residual export first")

    def leaf(work: Path, n_steps: int) -> tuple:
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
                theta_recipe=THETA_LATENT_EDIT_GD_MATCHED if gd_matched_loss else THETA_LATENT_EDIT,
                theta_prescale=scale,
                theta_edit_lr=lr,
                theta_preferred_steps=n_steps,
                theta_merged_shared=str(MERGED_EXPORT),
                theta_train_data=f"/pkg/data/train_{user}.jsonl",
                theta_train_on_completions_only=gd_matched_loss,
                theta_gd_leaf_config=gd_matched_loss,
            )
        )
        if not patch.accepted or not patch.delta_lora:
            raise RuntimeError(f"theta leaf refused for {user}: {patch.gate}")
        return patch, json.loads((work / "theta_meta.json").read_text())

    _, zero_meta = leaf(Path(f"/tmp/theta0_{user}"), 0)
    if not zero_meta["equals_seed"]:
        raise RuntimeError(
            f"0-step latent edit differs from the seed for {user} "
            f"(max |Δ| {zero_meta['max_abs_diff_vs_seed']:.3e}); Theta decode is not deterministic here"
        )
    patch, meta = leaf(Path(f"/tmp/theta_{user}"), steps)
    meta["zero_step"] = {k: zero_meta[k] for k in ("equals_seed", "max_abs_diff_vs_seed")}
    _copy_dir(Path(patch.delta_lora), vol_theta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    return meta


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, retries=2, volumes={"/mnt/halo": volume})
def theta_four_way(user: str, base_model: str, tag: str) -> dict:
    """Residual-style four-way on the user's Theta leaf; reuses a finished eval of the same leaf."""
    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415

    vol_theta = _theta_volume_dir(user, tag)
    report = vol_theta / "four_way.json"
    if report.is_file():
        return json.loads(report.read_text())
    cases = [c for c in read_jsonl("/pkg/data/test.jsonl") if c.get("user") == user]
    four = run_residual_candidate_four_way(
        base_model=base_model,
        shared_adapter=SHARED_EXPORT,
        residual_adapter=vol_theta,
        merged_shared=MERGED_EXPORT,
        cases=cases,
        random_dir=Path(f"/tmp/theta_random_{user}"),
    )
    result = {
        "n_cases": len(cases),
        "arms": four["arms"],
        "four_way": four["four_way"],
        "cases": four["cases"],
    }
    report.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(timeout=240 * 60, volumes={"/mnt/halo": volume})
def theta_both(
    base_model: str = "Qwen/Qwen3-0.6B",
    edit_steps: int | None = None,
    edit_lr: float | None = None,
    prescale: float | None = None,
    tag: str = "",
    gd_matched_loss: bool = False,
) -> dict:
    """Leaf then four-way per user, each its own call so a cancelled stage resumes from the volume."""
    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/pkg/src")
    from halo_pers.tree.theta_edit import DEFAULT_EDIT_LR, DEFAULT_EDIT_STEPS, DEFAULT_PRESCALE  # noqa: PLC0415
    from halo_pers.tree.update import THETA_LATENT_EDIT, THETA_LATENT_EDIT_GD_MATCHED  # noqa: PLC0415

    steps = DEFAULT_EDIT_STEPS if edit_steps is None else edit_steps
    lr = DEFAULT_EDIT_LR if edit_lr is None else edit_lr
    scale = DEFAULT_PRESCALE if prescale is None else prescale
    vol_tag = _effective_tag(tag, gd_matched_loss)
    out: dict = {
        "base_model": base_model,
        "recipe": THETA_LATENT_EDIT_GD_MATCHED if gd_matched_loss else THETA_LATENT_EDIT,
        "edit_steps": steps,
        "edit_lr": lr,
        "prescale": scale,
        "tag": vol_tag,
        "gd_matched_loss": gd_matched_loss,
        "users": {},
    }
    for user in ("u1", "u2"):
        meta = theta_leaf.remote(user, base_model, steps, lr, scale, vol_tag, gd_matched_loss)
        four = theta_four_way.remote(user, base_model, vol_tag)
        out["users"][user] = {
            "adapter_out": str(_theta_volume_dir(user, vol_tag)),
            "zero_step": meta["zero_step"],
            "theta": meta,
            **four,
        }
    volume.reload()
    _volume_report(vol_tag).write_text(json.dumps(out, indent=2) + "\n")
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
    tag: str = "",
    from_volume: bool = False,
    gd_matched_loss: bool = False,
) -> None:
    """Run both users, or with ``--from-volume`` summarize the last run's report from the volume."""
    for path in (CASES, TRAIN_U1, TRAIN_U2):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    vol_tag = _effective_tag(tag, gd_matched_loss)
    if from_volume:
        report = _volume_report(vol_tag).relative_to("/mnt/halo")
        result = json.loads(b"".join(volume.read_file(str(report))))
    else:
        result = theta_both.remote(
            edit_steps=edit_steps,
            edit_lr=edit_lr,
            prescale=prescale,
            tag=tag,
            gd_matched_loss=gd_matched_loss,
        )
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    suffix = f"-{vol_tag}" if vol_tag else ""
    report_path = LOCAL_REPORT / f"theta_four_way{suffix}.json"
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

    summary_path = LOCAL_REPORT / f"theta_four_way_summary{suffix}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(f"wrote {report_path}\n")
    sys.stdout.write(f"wrote {summary_path}\n")
