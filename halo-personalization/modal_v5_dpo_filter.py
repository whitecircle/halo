"""v5 DPO filter: Adam on the latent code and on the LoRA factors, one labeled pair, kl_beta 0.

Factor lock and scoring use an L4. The latent probe and the full latent run try an L40S
first and fall back to an A100-80GB only if that card runs out of memory. The entrypoint
stops before a stage whose timeout cost would cross the spend cap. No GRPO and no TL;DR.

  modal run modal_v5_dpo_filter.py --spend-cap 15
"""

from __future__ import annotations

import json
import shutil
import sys
import time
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

APP_NAME = "halo-v5-dpo-filter"
RECIPE = "dpo-kl0-v1"
LOCAL_ROOT = Path(__file__).resolve().parent
SRC = LOCAL_ROOT / "src"
CASES = LOCAL_ROOT / "data" / "holdout_hard.jsonl"
TRAIN_U1 = LOCAL_ROOT / "data" / "train_u1.jsonl"
TRAIN_U2 = LOCAL_ROOT / "data" / "train_u2.jsonl"
TRAIN_META = LOCAL_ROOT / "data" / "train_meta.jsonl"
BASE_MODEL = "Qwen/Qwen3-0.6B"
KL_BETA = 0.0
SPEND_CAP_DEFAULT = 15.0
# Leave a dollar of slack under the cap for container startup outside the function body.
SPEND_GUARD = 14.0

# Modal base rates, GPU $/h, from the December 2026 price page. Host RAM is $0.008 / GiB-h.
GPU_USD_PER_HOUR = {"L4": 0.74, "L40S": 1.99, "A100-80GB": 2.69}
RAM_USD_PER_GIB_HOUR = 0.008

DPO_ROOT = EXPORT_ROOT / "dpo-v5"

volume = native_runs_volume()
image = attach_halo_completion_labels(
    debian_wsp_image(
        src=SRC,
        extra_env={
            "PYTHONPATH": "/pkg/src:/pkg",
            "HF_HOME": "/mnt/halo/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        extra_pip=("openai", "wsl-theta==1.0.1", "diffusers>=0.30"),
        local_files=(
            (CASES, "/pkg/data/test.jsonl"),
            (TRAIN_U1, "/pkg/data/train_u1.jsonl"),
            (TRAIN_U2, "/pkg/data/train_u2.jsonl"),
            (TRAIN_META, "/pkg/data/train_meta.jsonl"),
        ),
    ),
    repo_root=LOCAL_ROOT.parent,
)
app = modal.App(APP_NAME, image=image)
nebius = modal.Secret.from_local_environ(["NEBIUS_API_KEY"])


def stage_cost(seconds: float, gpu: str, memory_gib: int) -> float:
    """GPU plus the requested host RAM for a measured or timeout duration."""
    hours = seconds / 3600
    return hours * GPU_USD_PER_HOUR[gpu] + hours * memory_gib * RAM_USD_PER_GIB_HOUR


def _boot() -> None:
    sys.path.insert(0, "/pkg")
    sys.path.insert(0, "/pkg/src")


def _leaf_dir(user: str, space: str) -> Path:
    return DPO_ROOT / f"{user}-{space}"


def _read_meta(path: Path, expect: dict) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if all(payload.get(key) == value for key, value in expect.items()):
        return payload
    return None


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _publish_adapter(src: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest)


def _factor_summary(payload: dict, lr: float) -> dict:
    from halo_pers.preference_pairs import summarize_loss_log  # noqa: PLC0415

    summary = summarize_loss_log(payload["loss_log"])
    summary["lr"] = lr
    summary["loss_log"] = payload["loss_log"]
    summary["reference_gap_first"] = summary.get("reference_gap_first")
    return summary


@app.function(gpu="L4", timeout=40 * 60, memory=32768, retries=0, volumes={"/mnt/halo": volume})
def factor_lock() -> dict:
    """Three full factor trajectories on u1. Keeps the winning adapter when one rate falls."""
    _boot()
    from halo_pers.preference_pairs import FACTOR_LRS, resolve_factor_lr  # noqa: PLC0415
    from halo_pers.tree.sft_edit import export_factor_edit  # noqa: PLC0415

    started = time.time()
    path = DPO_ROOT / "factor-lock-u1.json"
    cached = _read_meta(path, {"recipe": RECIPE, "complete": True})
    if cached is not None:
        cached["seconds"] = 0.0
        cached["reused"] = True
        return cached
    runs = []
    payloads: dict[float, dict] = {}
    for lr in FACTOR_LRS:
        work = Path(f"/tmp/dpo-factor-lock-{lr}")
        if work.exists():
            shutil.rmtree(work)
        payload = export_factor_edit(
            work_dir=work,
            seed_adapter=residual_seed_dir("u1"),
            merged_shared=MERGED_EXPORT,
            train_data="/pkg/data/train_u1.jsonl",
            train_meta="/pkg/data/train_meta.jsonl",
            user="u1",
            lr=lr,
            device="cuda",
            loss_kind="dpo",
            kl_beta=KL_BETA,
        )
        summary = _factor_summary(payload, lr)
        summary["edit_energy"] = payload.get("edit_energy")
        summary["similarity_vs_seed"] = payload.get("similarity_vs_seed")
        runs.append(summary)
        payloads[lr] = payload
    chosen = resolve_factor_lr(runs)
    u1 = None
    if chosen is not None:
        dest = _leaf_dir("u1", "factor")
        _publish_adapter(Path(payloads[chosen]["adapter_out"]), dest)
        meta = {**payloads[chosen], "recipe": RECIPE, "space": "factor", "gpu": "L4"}
        _write_json(dest / "dpo_meta.json", meta)
        u1 = {"adapter": str(dest), "lr": chosen}
    result = {
        "recipe": RECIPE,
        "complete": True,
        "runs": runs,
        "chosen_lr": chosen,
        "u1": u1,
        "seconds": time.time() - started,
        "gpu": "L4",
        "memory_gib": 32,
        "reused": False,
    }
    _write_json(path, result)
    volume.commit()
    return result


def _latent_probe_body(gpu: str, memory_gib: int) -> dict:
    _boot()
    from halo_pers.preference_pairs import (  # noqa: PLC0415
        LATENT_PROBE_LRS,
        LATENT_PROBE_STEPS,
        summarize_loss_log,
    )
    from halo_pers.tree.theta_edit import probe_theta_dpo  # noqa: PLC0415

    started = time.time()
    path = DPO_ROOT / f"latent-probe-u1-{gpu}.json"
    cached = _read_meta(path, {"recipe": RECIPE, "complete": True, "gpu": gpu})
    if cached is not None:
        cached["seconds"] = 0.0
        cached["reused"] = True
        return cached
    probed = probe_theta_dpo(
        seed_adapter=residual_seed_dir("u1"),
        merged_shared=MERGED_EXPORT,
        train_data="/pkg/data/train_u1.jsonl",
        train_meta="/pkg/data/train_meta.jsonl",
        user="u1",
        rates=LATENT_PROBE_LRS,
        steps=LATENT_PROBE_STEPS,
        device="cuda",
        kl_beta=KL_BETA,
    )
    runs = []
    for row in probed:
        summary = summarize_loss_log(row["loss_log"])
        summary["lr"] = row["lr"]
        summary["loss_log"] = row["loss_log"]
        summary["shell"] = row["shell"]
        runs.append(summary)
    result = {
        "recipe": RECIPE,
        "complete": True,
        "gpu": gpu,
        "memory_gib": memory_gib,
        "runs": runs,
        "seconds": time.time() - started,
        "reused": False,
    }
    _write_json(path, result)
    volume.commit()
    return result


@app.function(
    gpu="L40S",
    timeout=40 * 60,
    memory=32768,
    retries=0,
    volumes={"/mnt/halo": volume},
    secrets=[nebius],
)
def latent_probe() -> dict:
    """Four 10-step latent rates on one L40S, decoder loaded once."""
    return _latent_probe_body("L40S", 32)


@app.function(
    gpu="A100-80GB",
    timeout=30 * 60,
    memory=65536,
    retries=0,
    volumes={"/mnt/halo": volume},
    secrets=[nebius],
)
def latent_probe_a100() -> dict:
    """Same 10-step probe on the A100-80GB when the L40S cannot hold the decode."""
    return _latent_probe_body("A100-80GB", 64)


def _latent_train_body(user: str, lr: float, gpu: str, memory_gib: int) -> dict:
    _boot()
    from halo_pers.tree.gd import GD_MAX_STEPS  # noqa: PLC0415
    from halo_pers.tree.theta_edit import export_theta_latent_edit  # noqa: PLC0415

    started = time.time()
    dest = _leaf_dir(user, "latent")
    meta_path = dest / "dpo_meta.json"
    cached = _read_meta(meta_path, {"recipe": RECIPE, "lr": lr, "kl_beta": KL_BETA, "steps": GD_MAX_STEPS})
    if cached is not None:
        cached["seconds"] = 0.0
        cached["reused"] = True
        cached["gpu"] = gpu
        return cached
    work = Path(f"/tmp/dpo-latent-{user}")
    if work.exists():
        shutil.rmtree(work)
    payload = export_theta_latent_edit(
        work_dir=work,
        seed_adapter=residual_seed_dir(user),
        merged_shared=MERGED_EXPORT,
        train_data=f"/pkg/data/train_{user}.jsonl",
        train_meta="/pkg/data/train_meta.jsonl",
        user=user,
        steps=GD_MAX_STEPS,
        lr=lr,
        device="cuda",
        loss_kind="dpo",
        kl_beta=KL_BETA,
    )
    _publish_adapter(Path(payload["adapter_out"]), dest)
    payload["recipe"] = RECIPE
    payload["space"] = "latent"
    payload["gpu"] = gpu
    payload["seconds"] = time.time() - started
    payload["memory_gib"] = memory_gib
    payload["reused"] = False
    _write_json(dest / "dpo_meta.json", payload)
    volume.commit()
    return payload


@app.function(gpu="L4", timeout=25 * 60, memory=32768, retries=0, volumes={"/mnt/halo": volume})
def factor_train(user: str, lr: float) -> dict:
    """One 320-step factor DPO leaf. u1 is normally kept by the lock instead."""
    _boot()
    from halo_pers.tree.gd import GD_MAX_STEPS  # noqa: PLC0415
    from halo_pers.tree.sft_edit import export_factor_edit  # noqa: PLC0415

    started = time.time()
    dest = _leaf_dir(user, "factor")
    meta_path = dest / "dpo_meta.json"
    cached = _read_meta(meta_path, {"recipe": RECIPE, "lr": lr, "kl_beta": KL_BETA, "steps": GD_MAX_STEPS})
    if cached is not None:
        cached["seconds"] = 0.0
        cached["reused"] = True
        cached["gpu"] = "L4"
        return cached
    work = Path(f"/tmp/dpo-factor-{user}")
    if work.exists():
        shutil.rmtree(work)
    payload = export_factor_edit(
        work_dir=work,
        seed_adapter=residual_seed_dir(user),
        merged_shared=MERGED_EXPORT,
        train_data=f"/pkg/data/train_{user}.jsonl",
        train_meta="/pkg/data/train_meta.jsonl",
        user=user,
        steps=GD_MAX_STEPS,
        lr=lr,
        device="cuda",
        loss_kind="dpo",
        kl_beta=KL_BETA,
    )
    _publish_adapter(Path(payload["adapter_out"]), dest)
    payload["recipe"] = RECIPE
    payload["space"] = "factor"
    payload["gpu"] = "L4"
    payload["seconds"] = time.time() - started
    payload["memory_gib"] = 32
    payload["reused"] = False
    _write_json(dest / "dpo_meta.json", payload)
    volume.commit()
    return payload


@app.function(
    gpu="L40S",
    timeout=70 * 60,
    memory=32768,
    retries=0,
    volumes={"/mnt/halo": volume},
    secrets=[nebius],
)
def latent_train(user: str, lr: float) -> dict:
    """320-step latent DPO on the L40S."""
    return _latent_train_body(user, lr, "L40S", 32)


@app.function(
    gpu="A100-80GB",
    timeout=55 * 60,
    memory=65536,
    retries=0,
    volumes={"/mnt/halo": volume},
    secrets=[nebius],
)
def latent_train_a100(user: str, lr: float) -> dict:
    """320-step latent DPO on the A100-80GB."""
    return _latent_train_body(user, lr, "A100-80GB", 64)


@app.function(gpu="L4", timeout=20 * 60, memory=32768, retries=0, volumes={"/mnt/halo": volume})
def score_leaf(user: str, space: str) -> dict:
    """Greedy letter counts for one saved leaf. The count is the sum of preferred hits."""
    _boot()
    from halo_pers.eval.four_way import outcome_counts, run_residual_candidate_four_way  # noqa: PLC0415
    from halo_pers.io import read_jsonl  # noqa: PLC0415

    started = time.time()
    dest = _leaf_dir(user, space)
    report_path = dest / "four_way.json"
    if report_path.is_file():
        cached = json.loads(report_path.read_text())
        if cached.get("recipe") == RECIPE:
            cached["seconds"] = 0.0
            cached["reused"] = True
            return cached
    cases = [row for row in read_jsonl("/pkg/data/test.jsonl") if row.get("user") == user]
    four = run_residual_candidate_four_way(
        base_model=BASE_MODEL,
        shared_adapter=SHARED_EXPORT,
        residual_adapter=dest,
        merged_shared=MERGED_EXPORT,
        cases=cases,
        random_dir=Path(f"/tmp/dpo-random-{user}-{space}"),
    )
    counts = outcome_counts(four["cases"]["candidate"])
    result = {
        "recipe": RECIPE,
        "user": user,
        "space": space,
        "n_cases": len(cases),
        "outcome": counts,
        "arms": four["arms"],
        "preferred_by_slice": four["four_way"]["preferred_by_slice"]["candidate"],
        "seconds": time.time() - started,
        "gpu": "L4",
        "memory_gib": 32,
        "reused": False,
    }
    _write_json(report_path, result)
    volume.commit()
    return result


@app.function(timeout=10 * 60, volumes={"/mnt/halo": volume})
def publish(payload: dict) -> str:
    """Write the filter report onto the volume."""
    path = DPO_ROOT / "report.json"
    _write_json(path, payload)
    volume.commit()
    return str(path)


def _memory_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(bit in text for bit in ("out of memory", "oomkilled", "oom", "cuda error"))


def _needs_a100(exc: BaseException) -> bool:
    """The L40S could not run the decode, or this workspace has no L40S."""
    text = f"{type(exc).__name__} {exc}".lower()
    unavailable = any(bit in text for bit in ("invalid gpu", "gpu type", "unrecognized gpu", "no such gpu"))
    return _memory_failure(exc) or unavailable


def _call_cost(result: dict) -> float:
    seconds = float(result.get("seconds") or 0.0)
    gpu = str(result.get("gpu") or "L4")
    memory = int(result.get("memory_gib") or 32)
    if result.get("reused"):
        return 0.0
    return stage_cost(seconds, gpu, memory)


def _afford(spent: float, launches: list[tuple[int, str, int]], cap: float) -> bool:
    """True when measured spend plus these timeout costs stays under the guard."""
    extra = sum(stage_cost(timeout, gpu, memory) for timeout, gpu, memory in launches)
    return spent + extra <= cap


def _leaf_record(result: dict) -> dict:
    log = result.get("loss_log") or []
    first = log[0] if log else {}
    last = log[-1] if log else {}
    return {
        "lr": result.get("lr"),
        "edit_energy": result.get("edit_energy"),
        "shell": result.get("shell"),
        "similarity_vs_seed": result.get("similarity_vs_seed"),
        "loss_first": first.get("loss"),
        "loss_last": last.get("loss"),
        "reference_gap_first": first.get("reference_gap"),
        "token_kl": [row.get("token_kl") for row in log],
        "loss_log": log,
    }


@app.local_entrypoint()
def main(spend_cap: float = SPEND_CAP_DEFAULT) -> None:
    """Lock rates, train both spaces, score the leaves, and stop before the cap."""
    sys.path.insert(0, str(SRC))
    from halo_pers.preference_pairs import (  # noqa: PLC0415
        resolve_factor_lr,
        resolve_latent_lr,
        summarize_loss_log,
    )

    for path in (CASES, TRAIN_U1, TRAIN_U2, TRAIN_META):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    guard = SPEND_GUARD if spend_cap >= SPEND_CAP_DEFAULT else spend_cap
    report: dict = {"recipe": RECIPE, "spend_cap": spend_cap, "guard": guard, "calls": [], "stopped": None}
    spent = 0.0

    def note(name: str, call_id: str, result: dict | None, error: str | None = None) -> None:
        nonlocal spent
        cost = _call_cost(result) if result else 0.0
        spent += cost
        report["calls"].append(
            {
                "name": name,
                "call_id": call_id,
                "cost_usd": cost,
                "seconds": None if result is None else result.get("seconds"),
                "gpu": None if result is None else result.get("gpu"),
                "error": error,
            }
        )
        print(f"{name} call {call_id} cost ${cost:.3f} running total ${spent:.3f}", flush=True)

    if not _afford(0.0, [(40 * 60, "L4", 32), (40 * 60, "L40S", 32)], guard):
        report["stopped"] = "factor lock plus L40S probe timeout cost exceeds the cap before any GPU starts"
        print(json.dumps(report, indent=2))
        return

    factor_call = factor_lock.spawn()
    probe_call = latent_probe.spawn()
    print(f"spawned factor_lock {factor_call.object_id} and latent_probe {probe_call.object_id}", flush=True)
    factor = factor_call.get()
    note("factor_lock", factor_call.object_id, factor)
    report["factor_lock"] = {"chosen_lr": factor.get("chosen_lr"), "runs": factor.get("runs"), "u1": factor.get("u1")}
    latent_gpu = "L40S"
    try:
        probe = probe_call.get()
    except Exception as exc:
        note("latent_probe", probe_call.object_id, None, error=str(exc))
        if not _needs_a100(exc):
            report["stopped"] = f"latent probe failed before a fallback: {exc}"
            publish.remote(report)
            raise
        if not _afford(spent, [(30 * 60, "A100-80GB", 64)], guard):
            report["stopped"] = "L40S probe ran out of memory and the A100 probe does not fit under the cap"
            publish.remote(report)
            print(report["stopped"], flush=True)
            return
        a100 = latent_probe_a100.spawn()
        print(f"L40S probe ran out of memory; retrying on A100 as {a100.object_id}", flush=True)
        probe = a100.get()
        note("latent_probe_a100", a100.object_id, probe)
        latent_gpu = "A100-80GB"
    else:
        note("latent_probe", probe_call.object_id, probe)

    def refresh(runs: list[dict]) -> None:
        for row in runs:
            log = row.get("loss_log")
            if not log:
                continue
            fresh = summarize_loss_log(log)
            row["finite"] = fresh["finite"]
            row["falling"] = fresh["falling"]

    refresh(factor.get("runs") or [])
    refresh(probe.get("runs") or [])
    factor_lr = resolve_factor_lr(factor.get("runs") or [])
    latent_choice = resolve_latent_lr(probe["runs"])
    report["factor_lock"]["chosen_lr"] = factor_lr
    report["latent_probe"] = {"gpu": probe.get("gpu"), "choice": latent_choice, "runs": probe["runs"]}
    report["latent_gpu"] = latent_gpu
    latent_lr = latent_choice["lr"]
    per_user = (70 * 60, "L40S", 32) if latent_gpu == "L40S" else (55 * 60, "A100-80GB", 64)
    factor_users = []
    if factor_lr is not None:
        factor_users = ["u2"] if factor.get("u1") else ["u1", "u2"]
    planned: list[tuple[int, str, int]] = [(25 * 60, "L4", 32) for _ in factor_users]
    if latent_lr is not None:
        planned.extend([per_user, per_user])
    n_scores = int(factor.get("u1") is not None and factor_lr is not None) + len(planned)
    planned.extend((20 * 60, "L4", 32) for _ in range(n_scores))
    if planned and not _afford(spent, planned, guard):
        report["stopped"] = (
            f"measured ${spent:.2f} plus the remaining timeout cost does not fit under ${guard:.2f}. "
            "No full train was started."
        )
        publish.remote(report)
        print(report["stopped"], flush=True)
        return
    if factor_lr is None:
        report["factor_stopped"] = "no factor rate had a finite falling loss"
    if latent_lr is None:
        report["latent_stopped"] = "no latent rate stayed finite, falling, and under the blow-up cap"

    train_calls = []
    for user in factor_users:
        call = factor_train.spawn(user, factor_lr)
        train_calls.append((f"factor_{user}", call, "factor", user))
    if latent_lr is not None:
        train_fn = latent_train if latent_gpu == "L40S" else latent_train_a100
        for user in ("u1", "u2"):
            call = train_fn.spawn(user, latent_lr)
            train_calls.append((f"latent_{user}", call, "latent", user))

    trained: dict[tuple[str, str], dict] = {}
    if factor.get("u1") and factor_lr is not None:
        winner = next(row for row in factor["runs"] if float(row["lr"]) == float(factor_lr))
        trained[("u1", "factor")] = {
            "lr": factor_lr,
            "edit_energy": winner.get("edit_energy"),
            "similarity_vs_seed": winner.get("similarity_vs_seed"),
            "loss_log": winner.get("loss_log"),
            "loss_first": winner.get("loss_first"),
            "loss_last": winner.get("loss_last"),
            "reference_gap_first": winner.get("reference_gap_first"),
            "token_kl": [row.get("token_kl") for row in winner.get("loss_log") or []],
            "from_lock": True,
        }
    for name, call, space, user in train_calls:
        print(f"waiting {name} {call.object_id}", flush=True)
        try:
            result = call.get()
        except Exception as exc:
            note(name, call.object_id, None, error=str(exc))
            if space == "latent" and latent_gpu == "L40S" and _needs_a100(exc):
                if not _afford(spent, [(55 * 60, "A100-80GB", 64)], guard):
                    report[name] = {"error": str(exc), "fallback": "A100 does not fit under the cap"}
                    continue
                retry = latent_train_a100.spawn(user, latent_lr)
                print(f"{name} ran out of memory; retrying on A100 as {retry.object_id}", flush=True)
                try:
                    result = retry.get()
                except Exception as retry_exc:
                    note(f"{name}_a100", retry.object_id, None, error=str(retry_exc))
                    report[name] = {"error": str(retry_exc)}
                    continue
                note(f"{name}_a100", retry.object_id, result)
            else:
                report[name] = {"error": str(exc)}
                continue
        else:
            note(name, call.object_id, result)
        trained[(result.get("user"), space)] = _leaf_record(result)

    score_calls = []
    for user, space in sorted(trained):
        call = score_leaf.spawn(user, space)
        score_calls.append((f"score_{user}_{space}", call))
    report["scores"] = {}
    for name, call in score_calls:
        print(f"waiting {name} {call.object_id}", flush=True)
        try:
            result = call.get()
        except Exception as exc:
            note(name, call.object_id, None, error=str(exc))
            report["scores"][name] = {"error": str(exc)}
            continue
        note(name, call.object_id, result)
        report["scores"][name] = {
            "outcome": result.get("outcome"),
            "arms": result.get("arms"),
            "preferred_by_slice": result.get("preferred_by_slice"),
        }
    report["spent_usd_estimated"] = spent
    report["leaves_trained"] = {f"{user}-{space}": payload for (user, space), payload in trained.items()}
    try:
        report["volume_report"] = publish.remote(report)
    except Exception as exc:
        report["publish_error"] = str(exc)
    brief = {
        "spent_usd_estimated": spent,
        "stopped": report.get("stopped"),
        "factor_lr": factor_lr,
        "latent": latent_choice,
        "scores": report.get("scores"),
    }
    print(json.dumps(brief, indent=2), flush=True)
