"""CLI tests for structured ``msgspec.json`` output, ``schema``, ``--request-json``, and deterministic exit codes."""

from __future__ import annotations

import sys
from pathlib import Path

import msgspec
import pytest

from whitehalo.api import HaloClient, export_schemas
from whitehalo.cli import run_cli
from whitehalo.codec import decode_json, encode_json
from whitehalo.docker_api import UnixSocketEndpoint
from whitehalo.errors import ErrorCode, ExitCode
from whitehalo.types import (
    BuiltinExample,
    CliResponse,
    ContainerOptions,
    CustomMethod,
    EndpointUrl,
    ExecutionMode,
    LaunchRequest,
    NoAwsMount,
    NoEnvFile,
    NoScratch,
    ProbeServerRequest,
    RunResult,
    SchemaTarget,
    VersionInfo,
    parse_method_spec,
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


def test_cli_shell_json_routes_command_stdout_to_stderr_and_negative_overrides_work(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        rc = run_cli(
            ["shell", "--format", "json", "--", sys.executable, "-c", "print('HELLO' + '-FROM-SHELL')"],
            client=client,
        )
        assert rc == int(ExitCode.OK)
        captured = capsys.readouterr()
        resp = decode_json(captured.out, CliResponse[RunResult])
        assert resp.ok is True
        assert "HELLO-FROM-SHELL" not in captured.out
        assert "HELLO-FROM-SHELL" in captured.err

        rc_neg = run_cli(
            [
                "launch",
                "Custom/MyTrainer",
                "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                "--scratch",
                "none",
                "--dry-run",
                "--format",
                "json",
                "--",
                "--bias",
                "-0.5",
            ],
            client=client,
        )
        assert rc_neg == int(ExitCode.OK)
        resp_neg = decode_json(capsys.readouterr().out, CliResponse[RunResult])
        assert resp_neg.data is not None
        assert "Custom/MyTrainer" in resp_neg.data.plan.argv
        assert "--bias=-0.5" in resp_neg.data.plan.argv

    assert parse_method_spec("Custom/MyTrainer") == CustomMethod(name="Custom/MyTrainer")
    assert run_cli(["version", "--format", "json", "--", "--stray"]) == int(ExitCode.USAGE)
    with pytest.raises(ValueError, match="finite"):
        ProbeServerRequest(endpoint=EndpointUrl(value="http://127.0.0.1:8000"), timeout_seconds=float("nan"))


def test_cli_request_json_rejects_extra_flags_overrides_preserve_strings_and_warnings_render_in_text(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with HaloClient(mode=ExecutionMode.CONTAINER, cwd=tmp_path) as client:
        # Defect 1 & secret hygiene: --request-json + --env must reject without executing or leaking the value
        rc = run_cli(
            [
                "shell",
                "--request-json",
                '{"command":["echo","EXECUTED"]}',
                "--dry-run",
                "--env",
                "API_KEY=never-leak-this",
                "--format",
                "json",
            ],
            client=client,
        )
        assert rc == int(ExitCode.USAGE)
        captured = capsys.readouterr()
        assert "EXECUTED" not in captured.out
        assert "EXECUTED" not in captured.err
        assert "never-leak-this" not in captured.out
        assert "--dry-run" in captured.out
        assert "--env" in captured.out

        # Defect 10: --run_name=007 stays "007", not 7; --version=1.20 stays "1.20"
        rc_ov = run_cli(
            [
                "launch",
                "sft",
                "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                "--dry-run",
                "--format",
                "json",
                "--",
                "--run_name=007",
                "--version=1.20",
            ],
            client=client,
        )
        assert rc_ov == int(ExitCode.OK)
        resp_ov = decode_json(capsys.readouterr().out, CliResponse[RunResult])
        assert resp_ov.data is not None
        assert "--run_name=007" in resp_ov.data.plan.argv
        assert "--version=1.20" in resp_ov.data.plan.argv

        # Defect 8: --env secret is redacted in JSON and not echoed after foreground text run
        rc_env = run_cli(
            [
                "shell",
                "--env",
                "API_KEY=super-secret-token",
                "--format",
                "json",
                "--dry-run",
            ],
            client=client,
        )
        assert rc_env == int(ExitCode.OK)
        env_out = capsys.readouterr().out
        assert "super-secret-token" not in env_out
        assert "<redacted>" in env_out

    # Defect 5: plan warnings render to stderr in text mode
    absent = UnixSocketEndpoint(socket_path=tmp_path / "absent.sock")
    with HaloClient(mode=ExecutionMode.DOCKER, cwd=tmp_path, docker_endpoint=absent) as docker_client:
        rc_warn = run_cli(
            [
                "launch",
                "sft",
                "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml",
                "--arch",
                "blackwell",
                "--scratch",
                "none",
                "--dry-run",
                "--format",
                "text",
            ],
            client=docker_client,
        )
        assert rc_warn == int(ExitCode.OK)
        warn_cap = capsys.readouterr()
        assert "warning:" in warn_cap.err
        assert "No scratch volume" in warn_cap.err
        assert "warning: Dry run without a container engine" in warn_cap.err


def test_cli_parses_the_container_host_only_for_commands_that_reach_the_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DOCKER_HOST", "ssh://me@gpu-node")
    monkeypatch.setenv("HALO_IN_CONTAINER", "0")
    probe = ["probe-server", "http://127.0.0.1:9", "--timeout", "1", "--format", "json"]
    assert run_cli(probe) == int(ExitCode.SERVER_UNREACHABLE)
    dry = ["launch", "sft", "examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml", "--arch", "blackwell", "--dry-run"]
    assert run_cli([*dry, "--format", "json"]) == int(ExitCode.USAGE)
    assert "ssh://me@gpu-node" in capsys.readouterr().out

    monkeypatch.setenv("HALO_IN_CONTAINER", "1")
    assert run_cli(["shell", "--scratch", "none", "--format", "json", "--", sys.executable, "-c", "pass"]) == 0
    assert run_cli(["images", "--format", "json"]) == int(ExitCode.OK)
    run_cli(["doctor", "--scratch", "none", "--env-file", "none", "--format", "json"])
    assert "invalid_request" not in capsys.readouterr().out
