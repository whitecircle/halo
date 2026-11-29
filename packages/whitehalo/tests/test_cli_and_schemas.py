"""CLI tests for structured ``msgspec.json`` output, ``schema``, ``--request-json``, and deterministic exit codes."""

from __future__ import annotations

from pathlib import Path

import msgspec
import pytest

from whitehalo.api import HaloClient, export_schemas
from whitehalo.cli import run_cli
from whitehalo.codec import decode_json, encode_json
from whitehalo.errors import ErrorCode, ExitCode
from whitehalo.types import (
    BuiltinExample,
    CliResponse,
    ContainerOptions,
    CustomMethod,
    ExecutionMode,
    LaunchRequest,
    NoAwsMount,
    NoEnvFile,
    NoScratch,
    RunResult,
    SchemaTarget,
    VersionInfo,
)


@pytest.mark.parametrize("target", list(SchemaTarget))
def test_every_schema_target_emits_valid_json_schema(target: SchemaTarget) -> None:
    raw = export_schemas(target)
    doc = msgspec.json.decode(raw)
    assert doc["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert isinstance(doc["schemas"], dict) and len(doc["schemas"]) >= 1


def test_cli_version_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_cli(["version", "--format", "json"])
    assert rc == int(ExitCode.OK)
    out = capsys.readouterr().out
    resp = decode_json(out, CliResponse[VersionInfo])
    assert resp.ok is True
    assert resp.command == "version"
    assert resp.data is not None
    assert resp.data.quarantine_days == 60


def test_cli_launch_dry_run_accepts_custom_method_and_overrides(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        rc = run_cli(
            [
                "launch",
                "my-custom-sft",
                "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                "-n",
                "2",
                "--scratch",
                "none",
                "--dry-run",
                "--format",
                "json",
                "--",
                "--report_to=none",
                "--max_steps=10",
            ],
            client=client,
        )
    assert rc == int(ExitCode.OK)
    resp = decode_json(capsys.readouterr().out, CliResponse[RunResult])
    assert resp.ok is True
    assert resp.data is not None
    assert resp.data.dry_run is True
    assert "my-custom-sft" in resp.data.plan.argv
    assert "--report_to=none" in resp.data.plan.argv
    assert "--max_steps=10" in resp.data.plan.argv


def test_cli_launch_accepts_agent_request_json_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = LaunchRequest(
        method=CustomMethod(name="research/custom-grpo"),
        config=BuiltinExample(relative_path="examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        container=ContainerOptions(scratch=NoScratch(), env_file=NoEnvFile(), aws=NoAwsMount()),
        dry_run=True,
    )
    req_file = tmp_path / "req.json"
    req_file.write_bytes(encode_json(req))

    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        rc = run_cli(["launch", "--request-json", f"@{req_file}", "--format", "json"], client=client)

    assert rc == int(ExitCode.OK)
    resp = decode_json(capsys.readouterr().out, CliResponse[RunResult])
    assert resp.ok is True
    assert resp.data is not None
    assert "research/custom-grpo" in resp.data.plan.argv


def test_cli_refuses_multinode_torchrun_flags_with_usage_exit_code(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        rc = run_cli(
            [
                "launch",
                "sft",
                "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                "--dry-run",
                "--format",
                "json",
                "--",
                "--nnodes=2",
            ],
            client=client,
        )
    assert rc == int(ExitCode.USAGE)
    resp = decode_json(capsys.readouterr().out, CliResponse[None])
    assert resp.ok is False
    assert resp.error is not None
    assert resp.error.code is ErrorCode.INVALID_REQUEST


def test_cli_schema_outputs_pure_json_schema(capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_cli(["schema", "launch"])
    assert rc == int(ExitCode.OK)
    doc = msgspec.json.decode(capsys.readouterr().out)
    assert "LaunchRequest" in doc["schemas"]
    assert "CommandPlan" in doc["schemas"]
