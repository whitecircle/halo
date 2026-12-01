"""Train Qwen3-4B with GRPO + White Circle security policies on Modal B200/H200/H100.

Usage:
    modal run train_modal.py --config configs/qwen3-4b-secure-code-whitecircle.yaml

Requires:
    - Modal secrets: huggingface-secret, whitecircle-secret
    - Modal Volume: halo-runs (created automatically)
"""

from pathlib import Path

import modal

app = modal.App("halo-secure-code-grpo")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=4 * 3600,
)
def train(config: str = "configs/qwen3-4b-secure-code-whitecircle.yaml"):
    import subprocess

    # Step 1: Prepare BaxBench prompts
    print("=== Preparing BaxBench prompts ===")
    subprocess.run(
        ["python", "-m", "halo.entrypoints.script", "prepare-baxbench-prompts",
         "--output-dir", "data/baxbench"],
        check=True,
        cwd="/workspace",
    )

    # Step 2: Create White Circle policies
    import os
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
    if env_id:
        print("=== Creating White Circle policies ===")
        result = subprocess.run(
            ["python", "-m", "halo.entrypoints.script", "create-whitecircle-policies",
             "--environment-id", env_id,
             "--policies", "policies-extended.json"],
            capture_output=True, text=True,
            cwd="/workspace",
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"Policy creation stderr: {result.stderr}")

    # Step 3: Start vLLM server on GPU 0
    print("=== Starting vLLM server ===")
    vllm_proc = subprocess.Popen(
        ["python", "-m", "vllm.entrypoints.openai.api_server",
         "--model", "Qwen/Qwen3-4B-Instruct-2507",
         "--port", "8000",
         "--tensor-parallel-size", "1",
         "--gpu-memory-utilization", "0.9"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
        cwd="/workspace",
    )

    # Wait for server
    import time
    import urllib.request
    for _ in range(120):
        try:
            urllib.request.urlopen("http://localhost:8000/health")
            break
        except Exception:
            time.sleep(2)
    else:
        raise RuntimeError("vLLM server failed to start")
    print("vLLM server ready")

    # Step 4: Train
    print(f"=== Training with {config} ===")
    subprocess.run(
        ["python", "-m", "halo.entrypoints.script", "launch", "grpo/online", config,
         "--", "--report_to=none"],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"},
        check=True,
        cwd="/workspace",
    )

    # Step 5: Copy checkpoints to volume
    print("=== Saving checkpoints ===")
    subprocess.run(
        ["cp", "-r", "checkpoints/", "/mnt/halo/checkpoints/"],
        cwd="/workspace",
    )

    vllm_proc.terminate()
    volume.commit()
    print("=== Training complete ===")


@app.local_entrypoint()
def main(config: str = "configs/qwen3-4b-secure-code-whitecircle.yaml"):
    train.remote(config)
