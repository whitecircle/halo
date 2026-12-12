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
    modal run dj_modal/run_dj.py::rescore_grpo --checkpoint checkpoint-100 --genre-weight 0.2   # genre reward,
    modal run dj_modal/run_dj.py::train_grpo --checkpoint checkpoint-100 --genre-weight 0.2     # reusing samples
    (score DPO / GRPO with select --run dpo|grpo and final_test --run dpo|grpo --checkpoint ...)
    modal run dj_modal/run_dj.py::general_check --only base               # 7. general-skills gate: base now
    modal run dj_modal/run_dj.py::general_check --adapter grpo-312/checkpoint-225 --name grpo-225   # ... vs trained
    (see docs/general_check.md)
    DJ_DATASET=dj6k modal run dj_modal/run_dj.py::try_model --request "rainy evening, no rock, 6 songs" --compare
    modal run dj_modal/run_dj.py::merge_final --run grpo-312 --checkpoint checkpoint-225  # 8. one full model for the Hub

Results stay on the Modal Volume "halo-runs" under /dj:
    modal volume ls halo-runs /dj/reports
    modal volume get halo-runs /dj/reports ./dj-reports
"""

import json
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
DJ_CODE = HERE.parent  # root of the halo-dj code
GPU = "H100"  # a 4B LoRA fits easily on one H100 (Hopper image below)

ROOT = Path("/mnt/halo")
# DJ_DATASET=dj6k modal run ... keeps a second dataset and all its runs in their own folder
DJ = ROOT / os.environ.get("DJ_DATASET", "dj")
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
            "DJ_DATASET": DJ.name,  # read when the image is defined locally, so the container sees the same folder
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


def _train(method, config_name, run_name, dataset, max_steps, model=None, overrides=None):
    import yaml
    import whitehalo as wh

    _dirs()
    _need(dataset, "Run prepare first.")
    cfg = yaml.safe_load(open(f"{CODE}/configs/training/{config_name}", encoding="utf-8"))
    cfg["dataset"] = str(dataset)
    cfg["output_dir"] = str(CKPT / run_name)
    if model:
        cfg["model_name_or_path"] = str(model)
    cfg.update(overrides or {})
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
def train_sft(max_steps: int = 0, save_every: int = 0):
    """Step 2: SFT on sft_train, evaluated on sft_val. --max-steps 5 for a smoke test.
    --save-every N saves (and keeps) a checkpoint every N steps instead of the config's 25."""
    overrides = dict(save_steps=save_every, eval_steps=save_every) if save_every else None
    _train("sft", "sft-qwen3-4b-dj-lora.yaml", "sft-smoke" if max_steps else "sft", DJ / "sft", max_steps,
           overrides=overrides)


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


def _grpo_data(checkpoint, genre_weight=0.0):
    tag = f"_genre{genre_weight:g}" if genre_weight else ""
    return DJ / "grpo" / f"offline_grpo_sft-{checkpoint}{tag}.jsonl"


@app.function(**GPU_FN)
def build_grpo(checkpoint: str, n_prompts: int = 1500, k: int = 8, genre_weight: float = 0.0):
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
    out = _grpo_data(checkpoint, genre_weight)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["python", "-m", "scripts.generation.build_offline_grpo", "--model", str(merged),
                    "--data", str(src), "--training-data", str(src), "--out", str(out),
                    "--k", str(k), "--n_prompts", str(n_prompts), "--batch_size", "16",
                    "--genre_weight", str(genre_weight)], cwd=CODE, check=True)
    volume.commit()


@app.function(image=image, volumes={str(ROOT): volume}, timeout=3600)
def rescore_grpo(checkpoint: str, genre_weight: float = 0.2):
    """Step 6a' (no GPU): reuse the completions build_grpo sampled and recompute rewards with a genre term."""
    src, groups = DJ / "grpo_input.jsonl", _grpo_data(checkpoint)
    _need(groups, "Run build_grpo first.")
    _need(src, "Run build_grpo first (it writes grpo_input.jsonl).")
    out = _grpo_data(checkpoint, genre_weight)
    subprocess.run(["python", "-m", "scripts.generation.build_offline_grpo", "--model", "unused",
                    "--data", str(src), "--training-data", str(src), "--out", str(out),
                    "--rescore", str(groups), "--genre_weight", str(genre_weight)], cwd=CODE, check=True)
    volume.commit()


@app.function(**GPU_FN)
def train_grpo(checkpoint: str, max_steps: int = 0, genre_weight: float = 0.0, save_every: int = 50):
    """Step 6b (optional): offline GRPO on the groups build_grpo wrote, on top of the merged SFT model.
    --genre-weight 0.2 trains on the genre-reward groups (from build_grpo or rescore_grpo) into run grpo-genre0.2."""
    import whitehalo as wh

    data = _grpo_data(checkpoint, genre_weight)
    _need(data, "Run build_grpo (or rescore_grpo for a genre weight) first.")
    run = "grpo" + (f"-genre{genre_weight:g}" if genre_weight else "")
    _train(lambda c: wh.grpo(c, mode=wh.GrpoMode.OFFLINE), "offline-grpo-qwen3-4b-dj-lora.yaml",
           run + "-smoke" if max_steps else run, data, max_steps, model=CKPT / f"sft-merged-{checkpoint}",
           # keep every checkpoint: the best one on eval_val can come early, and the config's limit of 10 drops it
           overrides=dict(save_total_limit=None, save_steps=save_every, eval_steps=save_every))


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
def final_test(checkpoint: str, run: str = "sft", test_from: str = ""):
    """Step 4: the chosen checkpoint on eval_test, once, with the baseline's settings.
    --test-from dj scores it on another dataset folder's eval_test (e.g. a dj6k model on the original test set)."""
    ck = CKPT / run / checkpoint
    _need(ck, "Pick a checkpoint from the select ranking.")
    data = ROOT / test_from / "data" / "eval_test.jsonl" if test_from else "eval_test.jsonl"  # an absolute path wins in DATA / data
    name = f"final_test_{run}_{checkpoint}" + (f"_on-{test_from}" if test_from else "")
    print(json.dumps(_evaluate(name, data, adapter=ck), indent=2))


@app.function(**GPU_FN)
def train_dpo(checkpoint: str, max_steps: int = 0, save_every: int = 0):
    """Step 5 (optional): merge the chosen SFT adapter, then DPO on dpo_train (val = dpo_val)."""
    _dirs()
    merged = _merged_sft(checkpoint)
    overrides = dict(save_total_limit=None, save_steps=save_every, eval_steps=save_every) if save_every else None
    _train("dpo", "dpo-qwen3-4b-dj-lora.yaml", "dpo-smoke" if max_steps else "dpo", DJ / "dpo", max_steps, model=merged,
           overrides=overrides)


@app.function(**GPU_FN)
def general_check(adapter: str = "", model: str = "", name: str = "trained", only: str = "both", limit: int = 0):
    """General-capability gate: base vs trained on IFEval, MMLU, GSM8K and BFCL samples (~30-60 min on an H100).

    --adapter is a LoRA dir, absolute or relative to /mnt/halo/dj/checkpoints (e.g. grpo/checkpoint-50); its
    adapter_config decides the model under it (the merged SFT model for DPO/GRPO) unless --model is given.
    --model alone checks a fully merged checkpoint. --only base runs the base model now; it is cached for later."""
    _dirs()
    cmd = ["python", "-m", "evaluation.general_check", "--out", str(REPORTS / "general"), "--only", only,
           "--trained_name", name, "--limit", str(limit)]
    resolve = lambda p: str(p if Path(p).is_absolute() else CKPT / p)
    if adapter:
        _need(Path(resolve(adapter)), "Upload the adapter to the volume or give its path under /mnt/halo/dj/checkpoints.")
        cmd += ["--trained_adapter", resolve(adapter)]
    if model:
        cmd += ["--trained_model", model if model.startswith("Qwen/") else resolve(model)]
    try:
        subprocess.run(cmd, cwd=CODE, check=True)
    finally:
        volume.commit()


@app.function(**GPU_FN)
def merge_final(run: str = "grpo-312", checkpoint: str = "checkpoint-225", sft_checkpoint: str = "checkpoint-125"):
    """Merge the chosen GRPO (or DPO) adapter into the merged SFT model: one full model for the Hub, so the
    judges' eval command needs only --model <repo> and no local adapter chain.
    Then: modal volume get halo-runs /dj/checkpoints/final-<run>-<checkpoint> ./final  and upload it to the Hub."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_sft = _merged_sft(sft_checkpoint)
    ck, out = CKPT / run / checkpoint, CKPT / f"final-{run}-{checkpoint}"
    _need(ck, "Pick the checkpoint from the select ranking.")
    model = AutoModelForCausalLM.from_pretrained(str(merged_sft), dtype=torch.bfloat16)
    PeftModel.from_pretrained(model, str(ck)).merge_and_unload().save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(merged_sft)).save_pretrained(str(out))
    volume.commit()
    print("saved", out)


@app.function(**GPU_FN)
def try_model(request: str = "", row: int = 0, model: str = "final-grpo-checkpoint-50", compare: bool = False):
    """Try a model by hand: your own request (e.g. "rainy evening, no rock, 6 songs") on the candidate songs of
    eval_test row --row (its own request if none given). --compare also runs the untrained base model.
    --model is a merged checkpoint under checkpoints/ (default: the submitted 6k model; DJ_DATASET=dj6k)."""
    import re
    from collections import Counter

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    data = [json.loads(l) for l in open(DATA / "eval_test.jsonl", encoding="utf-8") if l.strip()]
    src = data[row]
    system, user = src["prompt"][0], dict(src["prompt"][1])
    head, sep, cands_text = user["content"].partition("\n\nCandidate songs:\n")
    if request:
        user["content"] = request + sep + cands_text
    cands = {}
    for line in cands_text.splitlines():
        tid, rest = line.split(" | ", 1)
        title_artist, moods, genres = rest.split(" | ")
        cands[tid] = dict(artist=title_artist.rsplit(" — ", 1)[-1], title=title_artist.rsplit(" — ", 1)[0],
                          moods=moods.removeprefix("moods: "), genres=genres.removeprefix("genres: "))
    print(f'request: "{request or head}"\n{len(cands)} candidate songs; their genres:',
          ", ".join(f"{g} {n}" for g, n in Counter(g for c in cands.values() for g in c["genres"].split(", ") if g).most_common(15)))
    paths = [("DJ model", str(CKPT / model))] + ([("untrained", BASE_MODEL)] if compare else [])
    for label, path in paths:
        if path.startswith("/"):
            _need(Path(path), "Run merge_final first.")
        tok = AutoTokenizer.from_pretrained(path)
        llm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
        enc = tok.apply_chat_template([system, user], add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
        with torch.no_grad():
            out = llm.generate(**enc, do_sample=False, max_new_tokens=1200)
        text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ids = re.findall(r"track_\d+", text)
        per_artist = Counter(cands[i]["artist"] for i in ids if i in cands)
        print(f"\n== {label}: {len(ids)} songs" + "".join(f"  ✗ {a} ×{n}" for a, n in per_artist.items() if n > 2))
        for i in ids:
            c = cands.get(i)
            print(f"  ✗ {i} is not a candidate" if c is None else
                  f"  {c['artist'][:22]:22} {c['title'][:34]:34} moods: {c['moods'][:30]:30} genres: {c['genres']}")
        del llm
        torch.cuda.empty_cache()
