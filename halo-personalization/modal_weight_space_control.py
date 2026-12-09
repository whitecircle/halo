"""Weight-space controls for the Theta latent edit — hard-holdout-v5 four-way.

All start from the residual seed over the merged shared model, at an lr picked so the
product ‖ΔW‖ matches Theta's. ``ws_edit``: the Theta edit's own loop and loss on the
factors directly. ``ws_sft``: GD's SFTTrainer loss. ``gd``: the GD leaf (continue the shared
adapter on the base) at another lr. Each leaf and four-way reuses finished volume output.

  modal deploy modal_weight_space_control.py
  python -c "import modal; modal.Function.from_name('halo-weight-space-control', 'sweep').spawn('ws_edit', [1e-3, 2e-3])"
  python -c "import modal; modal.Function.from_name('halo-weight-space-control', 'evaluate').spawn('ws_edit', {'u1': 1e-3, 'u2': 1e-3}, 'matched')"
  modal run modal_weight_space_control.py --kind ws_edit --tag matched
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import modal
from modal_support import debian_wsp_image, native_runs_volume

APP_NAME = "halo-weight-space-control"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
TRAIN_U1 = LOCAL_ROOT / "data" / "train_u1.jsonl"
TRAIN_U2 = LOCAL_ROOT / "data" / "train_u2.jsonl"
LOCAL_REPORT = LOCAL_ROOT / "runs" / "wse" / "clean_shared_split"

BASE_MODEL = "Qwen/Qwen3-0.6B"
SHARED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean")
MERGED_EXPORT = Path("/mnt/halo/export/cw-stb-shared-clean-merged")
EXPORT_ROOT = Path("/mnt/halo/export")
KINDS = ("ws_edit", "ws_sft", "gd")
RESIDUAL_KINDS = ("ws_edit", "ws_sft")
USERS = ("u1", "u2")

volume = native_runs_volume()

image = debian_wsp_image(
    src=SRC,
    extra_pip=("datasets", "trl"),
    local_files=(
        (CASES, "/pkg/data/test.jsonl"),
        (TRAIN_U1, "/pkg/data/train_u1.jsonl"),
        (TRAIN_U2, "/pkg/data/train_u2.jsonl"),
    ),
)

app = modal.App(APP_NAME, image=image)


def _leaf_dir(kind: str, user: str, lr: float) -> Path:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    return EXPORT_ROOT / f"cw-stb-{user}-{kind}-lr{lr:g}"


def _report(kind: str, tag: str) -> Path:
    return EXPORT_ROOT / f"{kind}_control_{tag}.json"


@app.function(gpu="A10G", timeout=60 * 60, memory=32768, retries=2, volumes={"/mnt/halo": volume})
def train_leaf(kind: str, user: str, lr: float) -> dict:
    """Train one control leaf (320 steps, warmup 8, cosine) and return its product ‖ΔW‖ and losses."""
    sys.path.insert(0, "/pkg/src")
    from halo_pers.tree.editor import lora_delta_norm  # noqa: PLC0415
    from halo_pers.tree.gd import train_gd_leaf  # noqa: PLC0415
    from halo_pers.tree.sft_edit import export_factor_edit  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    out = _leaf_dir(kind, user, lr)
    meta_path = out / "control_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    if kind in RESIDUAL_KINDS:
        base, parent = MERGED_EXPORT, EXPORT_ROOT / f"cw-stb-{user}-residual-r8"
    else:
        base, parent = BASE_MODEL, SHARED_EXPORT
    work = Path(f"/tmp/{out.name}")
    if work.exists():
        shutil.rmtree(work)
    train_data = f"/pkg/data/train_{user}.jsonl"
    if kind == "ws_edit":
        edit = export_factor_edit(
            work_dir=work, seed_adapter=parent, merged_shared=base, train_data=train_data, user=user, lr=lr
        )
        leaf, logs = Path(edit["adapter_out"]), edit["loss_log"]
    else:
        leaf = train_gd_leaf(base_model=str(base), parent_adapter=parent, train_data=train_data, out_dir=work, lr=lr)
        logs = json.loads(next(work.glob("_train/checkpoint-*/trainer_state.json")).read_text())["log_history"]
    losses = [row["loss"] for row in logs if "loss" in row]

    def product_norm(adapter: Path) -> float:
        config = json.loads((adapter / "adapter_config.json").read_text())
        return lora_delta_norm(load_file(str(adapter / "adapter_model.safetensors")), config)

    meta = {
        "kind": kind,
        "user": user,
        "lr": lr,
        "base": str(base),
        "parent": str(parent),
        "product_norm": product_norm(leaf),
        "parent_product_norm": product_norm(parent),
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_log": logs,
    }
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(leaf, out, ignore=shutil.ignore_patterns("_train"))
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    volume.commit()
    return meta


@app.function(gpu="A10G", timeout=90 * 60, memory=32768, retries=2, volumes={"/mnt/halo": volume})
def four_way(kind: str, user: str, lr: float) -> dict:
    """Four-way on one control leaf: residual-style from the seed's kinds, leaf-style for ``gd``."""
    sys.path.insert(0, "/pkg/src")
    from halo_pers.eval.four_way import run_leaf_four_way, run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415

    leaf = _leaf_dir(kind, user, lr)
    report = leaf / "four_way.json"
    if report.is_file():
        return json.loads(report.read_text())
    cases = [c for c in read_jsonl("/pkg/data/test.jsonl") if c.get("user") == user]
    random_dir = Path(f"/tmp/random_{leaf.name}")
    if kind in RESIDUAL_KINDS:
        four = run_residual_candidate_four_way(
            base_model=BASE_MODEL,
            shared_adapter=SHARED_EXPORT,
            residual_adapter=leaf,
            merged_shared=MERGED_EXPORT,
            cases=cases,
            random_dir=random_dir,
        )
    else:
        four = run_leaf_four_way(
            base_model=BASE_MODEL, shared_adapter=SHARED_EXPORT, leaf_adapter=leaf, cases=cases, random_dir=random_dir
        )
    result = {"n_cases": len(cases), "arms": four["arms"], "four_way": four["four_way"]}
    report.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(timeout=120 * 60, volumes={"/mnt/halo": volume})
def sweep(kind: str, lrs: list[float]) -> list[dict]:
    """Train ``kind`` leaves for both users at each lr in parallel; norms and losses only."""
    calls = [(user, lr) for lr in lrs for user in USERS]
    metas = list(train_leaf.starmap([(kind, user, lr) for user, lr in calls]))
    return [{k: m[k] for k in ("user", "lr", "product_norm", "parent_product_norm", "loss_last")} for m in metas]


@app.function(timeout=180 * 60, volumes={"/mnt/halo": volume})
def evaluate(kind: str, lr_by_user: dict[str, float], tag: str) -> dict:
    """Train (or reuse) and four-way each user's ``kind`` leaf at its lr; writes the tagged report."""
    users = sorted(lr_by_user)
    metas = list(train_leaf.starmap([(kind, u, lr_by_user[u]) for u in users]))
    fours = list(four_way.starmap([(kind, u, lr_by_user[u]) for u in users]))
    out = {
        "kind": kind,
        "tag": tag,
        "users": {
            u: {
                **{k: v for k, v in meta.items() if k != "loss_log"},
                "adapter": str(_leaf_dir(kind, u, meta["lr"])),
                **four,
            }
            for u, meta, four in zip(users, metas, fours, strict=True)
        },
    }
    volume.reload()
    _report(kind, tag).write_text(json.dumps(out, indent=2) + "\n")
    volume.commit()
    return out


@app.local_entrypoint()
def main(kind: str = "ws_edit", tag: str = "matched") -> None:
    """Copy a finished ``evaluate`` report from the volume into the repo and print preferred rates."""
    report = _report(kind, tag)
    result = json.loads(b"".join(volume.read_file(str(report.relative_to("/mnt/halo")))))
    LOCAL_REPORT.mkdir(parents=True, exist_ok=True)
    (LOCAL_REPORT / report.name).write_text(json.dumps(result, indent=2) + "\n")
    for user, row in result["users"].items():
        rates = {arm: row["arms"][arm]["preferred"] for arm in row["arms"]}
        sys.stdout.write(f"{user} lr={row['lr']:g} product_norm={row['product_norm']:.2f} {rates}\n")
