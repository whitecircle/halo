"""HALO DJ on Modal: baseline, SFT, checkpoint selection, final test, DPO, offline GRPO.

Run from the root of the halo-dj code (the halo-dj repo, or halo-private/halo-dj).

One-time setup:
    modal volume put halo-runs <path to dj_dataset_v2>/data /dj/data
    modal run dj_modal/run_dj.py::prepare

Steps:
    modal run dj_modal/run_dj.py::baseline                 # 1. untrained model on eval_test
    modal run dj_modal/run_dj.py::train_sft --max-steps 5  #    smoke test (a few minutes)
    modal run dj_modal/run_dj.py::train_sft                # 2. full SFT on sft_train (val = sft_val)
    modal run dj_modal/run_dj.py::select                   # 3. score every checkpoint on eval_val
    modal run dj_modal/run_dj.py::final_test --checkpoint checkpoint-100   # 4. best one on eval_test, once
    modal run dj_modal/run_dj.py::train_dpo --checkpoint checkpoint-100    # 5. optional DPO
    modal run dj_modal/run_dj.py::build_grpo --checkpoint checkpoint-100   # 6. optional offline GRPO data
    modal run dj_modal/run_dj.py::train_grpo --checkpoint checkpoint-100   #    ... and training
    (score DPO / GRPO with select --run dpo|grpo and final_test --run dpo|grpo --checkpoint ...)

Results stay on the Modal Volume "halo-runs" under /dj:
    modal volume ls halo-runs /dj/reports
    modal volume get halo-runs /dj/reports ./dj-reports
"""

import json
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DJ_CODE = HERE.parent  # root of the halo-dj code
GPU = "H100"  # a 4B LoRA fits easily on one H100 (Hopper image below)

ROOT = Path("/mnt/halo")
DJ = ROOT / "dj"
DATA = DJ / "data"  # dj_dataset_v2/data, uploaded with `modal volume put`
CKPT = DJ / "checkpoints"
REPORTS = DJ / "reports"
CODE = "/root/halo-dj"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

app = modal.App("halo-dj")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(DJ_CODE / "evaluation", f"{CODE}/evaluation")
    .add_local_dir(DJ_CODE / "scripts", f"{CODE}/scripts")
    .add_local_dir(DJ_CODE / "configs", f"{CODE}/configs")
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
GPU_FN = dict(image=image, gpu=GPU, volumes={str(ROOT): volume}, timeout=8 * 3600)


def _dirs():
    for d in (ROOT / "hf/datasets", ROOT / "tmp", CKPT, REPORTS):
        d.mkdir(parents=True, exist_ok=True)


def _need(path: Path, hint: str):
    if not path.exists():
        raise SystemExit(f"Missing {path}. {hint}")


def _evaluate(name, data_file, adapter=None, seeds=(1, 2, 3), temperature=0.7, limit=0, batch_size=16):
    """Run the group's evaluation (generate + score) and return the aggregate scores."""
    _need(DATA / data_file, "Upload the data first (see the top of this file).")
    out = REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    data = str(DATA / data_file)
    if limit:  # score the same first N rows that were generated
        cut = out / f"data_first{limit}.jsonl"
        cut.write_text("".join(open(data, encoding="utf-8").readlines()[:limit]), encoding="utf-8")
        data = str(cut)
    model = BASE_MODEL
    if adapter:  # a DPO adapter sits on the merged SFT model, not on the base model
        base = json.loads((Path(adapter) / "adapter_config.json").read_text()).get("base_model_name_or_path")
        if base and Path(base).is_dir():
            model = base
    preds = []
    for s in seeds:
        p = out / f"preds_seed{s}.jsonl"
        cmd = ["python", "-m", "evaluation.generate_dj", "--model", model, "--data", data,
               "--out", str(p), "--seed", str(s), "--temperature", str(temperature), "--batch_size", str(batch_size)]
        if adapter:
            cmd += ["--adapter", str(adapter)]
        subprocess.run(cmd, cwd=CODE, check=True)
        preds.append(str(p))
    subprocess.run(["python", "-m", "evaluation.score_seeds", "--data", data, "--out", str(out / "result.json"), *preds],
                   cwd=CODE, check=True)
    volume.commit()
    return json.loads((out / "result.json").read_text())["aggregate"]


@app.function(image=image, volumes={str(ROOT): volume}, timeout=3600)
def prepare():
    """Turn the JSONL files into the train/test DatasetDicts the configs use (test = the val split)."""
    from datasets import DatasetDict, load_dataset

    for kind in ("sft", "dpo"):
        for split in ("train", "val"):
            _need(DATA / f"{kind}_{split}.jsonl", "Upload the data first (see the top of this file).")
        files = {"train": str(DATA / f"{kind}_train.jsonl"), "test": str(DATA / f"{kind}_val.jsonl")}
        dd = DatasetDict({k: load_dataset("json", data_files=v, split="train") for k, v in files.items()})
        dd.save_to_disk(str(DJ / kind))
        print(kind, {k: len(v) for k, v in dd.items()})
    volume.commit()


@app.function(**GPU_FN)
def baseline(limit: int = 0):
    """Step 1: the untrained model on eval_test (3 seeds, the same settings as the final test)."""
    _dirs()
    print(json.dumps(_evaluate("baseline_test" + (f"_first{limit}" if limit else ""), "eval_test.jsonl", limit=limit), indent=2))


def _train(method, config_name, run_name, dataset, max_steps, model=None):
    import yaml
    import whitehalo as wh

    _dirs()
    _need(dataset, "Run prepare first.")
    cfg = yaml.safe_load(open(f"{CODE}/configs/training/{config_name}", encoding="utf-8"))
    cfg["dataset"] = str(dataset)
    cfg["output_dir"] = str(CKPT / run_name)
    if model:
        cfg["model_name_or_path"] = str(model)
    if max_steps:  # smoke test: also evaluate and save once, to check those paths work
        cfg.update(max_steps=max_steps, eval_steps=max_steps, save_steps=max_steps)
    path = DJ / "configs" / f"{run_name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(path.read_text())
    import os

    os.chdir("/workspace")
    launch = getattr(wh, method) if isinstance(method, str) else method
    result = launch(wh.ConfigFile(path=path))
    volume.commit()
    if result.returncode != 0:
        raise SystemExit(f"Training failed with exit code {result.returncode}")
    print("Checkpoints:", sorted(p.name for p in (CKPT / run_name).glob("checkpoint-*")))


@app.function(**GPU_FN)
def train_sft(max_steps: int = 0):
    """Step 2: SFT on sft_train, evaluated on sft_val. --max-steps 5 for a smoke test."""
    _train("sft", "sft-qwen3-4b-dj-lora.yaml", "sft-smoke" if max_steps else "sft", DJ / "sft", max_steps)


def _merged_sft(checkpoint):
    """The chosen SFT adapter merged into the base model (built once, then reused)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ck, merged = CKPT / "sft" / checkpoint, CKPT / f"sft-merged-{checkpoint}"
    _need(ck, "Pick a checkpoint from the select ranking.")
    if not (merged / "config.json").exists():
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
        PeftModel.from_pretrained(model, str(ck)).merge_and_unload().save_pretrained(str(merged))
        AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(str(merged))
        volume.commit()
    return merged


@app.function(**GPU_FN)
def build_grpo(checkpoint: str, n_prompts: int = 1500, k: int = 8):
    """Step 6a (optional): sample k playlists per eval_train prompt from the merged SFT model, score them with eval.py."""
    import yaml
    from transformers import AutoTokenizer

    _dirs()
    _need(DATA / "eval_train.jsonl", "Upload the data first (see the top of this file).")
    merged = _merged_sft(checkpoint)
    rows = [json.loads(l) for l in open(DATA / "eval_train.jsonl", encoding="utf-8")]
    key = lambda p: json.dumps(p, ensure_ascii=False, sort_keys=True)
    held_out = {key(json.loads(l)["prompt"]) for f in ("eval_val.jsonl", "eval_test.jsonl")
                for l in open(DATA / f, encoding="utf-8")}
    if any(key(r["prompt"]) in held_out for r in rows):
        raise SystemExit("eval_train shares prompts with eval_val/eval_test: refusing to train on them.")
    cfg = yaml.safe_load(open(f"{CODE}/configs/training/offline-grpo-qwen3-4b-dj-lora.yaml", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(merged))
    texts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    longest = max(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    print(f"longest prompt: {longest} tokens (max_prompt_length {cfg['max_prompt_length']})")
    if longest > cfg["max_prompt_length"]:
        raise SystemExit("Prompts would be cut: raise max_prompt_length in the GRPO config.")
    # The builder's input check predates dj_dataset_v2: it wants an avoid_tags field (v2 has none, and eval.py
    # reads it as []) and prompts from the SFT split. eval_train is its own train-only split, checked above.
    src = DJ / "grpo_input.jsonl"
    src.write_text("".join(json.dumps({**r, "avoid_tags": r.get("avoid_tags", [])}, ensure_ascii=False) + "\n"
                           for r in rows), encoding="utf-8")
    out = DJ / "grpo" / f"offline_grpo_sft-{checkpoint}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "-m", "scripts.generation.build_offline_grpo", "--model", str(merged),
                    "--data", str(src), "--training-data", str(src), "--out", str(out),
                    "--k", str(k), "--n_prompts", str(n_prompts), "--batch_size", "16"], cwd=CODE, check=True)
    volume.commit()


@app.function(**GPU_FN)
def train_grpo(checkpoint: str, max_steps: int = 0):
    """Step 6b (optional): offline GRPO on the groups build_grpo wrote, on top of the merged SFT model."""
    import whitehalo as wh

    data = DJ / "grpo" / f"offline_grpo_sft-{checkpoint}.jsonl"
    _need(data, "Run build_grpo first.")
    _train(lambda c: wh.grpo(c, mode=wh.GrpoMode.OFFLINE), "offline-grpo-qwen3-4b-dj-lora.yaml",
           "grpo-smoke" if max_steps else "grpo", data, max_steps, model=CKPT / f"sft-merged-{checkpoint}")


@app.function(**GPU_FN)
def select(run: str = "sft"):
    """Step 3: score every checkpoint of a run on eval_val (greedy, 1 seed) and rank them."""
    _dirs()
    cks = sorted((CKPT / run).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    _need(cks[0] if cks else CKPT / run / "checkpoint-*", "Train first.")
    rows = []
    for ck in cks:
        done = REPORTS / f"select_{run}" / ck.name / "result.json"
        if done.exists():  # already scored in an earlier, interrupted run
            a = json.loads(done.read_text())["aggregate"]
        else:
            a = _evaluate(f"select_{run}/{ck.name}", "eval_val.jsonl", adapter=ck, seeds=(1,), temperature=0)
        c, r = a["constraints"]["constraints_ok"]["mean"], a["relevance"]
        m, g = r["mood_precision"]["mean"], r["gold_overlap"]["mean"]
        rows.append(((c + m + g) / 3, ck.name, c, m, g))
    rows.sort(reverse=True)
    lines = [f"{'checkpoint':<20} {'select':>7} {'constr':>7} {'mood':>7} {'gold':>7}"]
    lines += [f"{n:<20} {s:7.1f} {c:7.1f} {m:7.1f} {g:7.1f}" for s, n, c, m, g in rows]
    lines.append(f"\nbest on eval_val: {rows[0][1]}")
    (REPORTS / f"select_{run}" / "ranking.txt").write_text("\n".join(lines) + "\n")
    volume.commit()
    print("\n".join(lines))


@app.function(**GPU_FN)
def final_test(checkpoint: str, run: str = "sft"):
    """Step 4: the chosen checkpoint on eval_test, once, with the baseline's settings."""
    ck = CKPT / run / checkpoint
    _need(ck, "Pick a checkpoint from the select ranking.")
    print(json.dumps(_evaluate(f"final_test_{run}_{checkpoint}", "eval_test.jsonl", adapter=ck), indent=2))


@app.function(**GPU_FN)
def train_dpo(checkpoint: str, max_steps: int = 0):
    """Step 5 (optional): merge the chosen SFT adapter, then DPO on dpo_train (val = dpo_val)."""
    _dirs()
    merged = _merged_sft(checkpoint)
    _train("dpo", "dpo-qwen3-4b-dj-lora.yaml", "dpo-smoke" if max_steps else "dpo", DJ / "dpo", max_steps, model=merged)
