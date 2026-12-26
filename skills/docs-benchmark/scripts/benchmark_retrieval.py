#!/usr/bin/env python3
"""General multi-model documentation retrieval benchmark executing agent-authored query suites inside a bubblewrap-
sandboxed ``pi`` coding-agent harness over OpenRouter, comparing reasoning length, tool calls, latency and accuracy
with paired non-parametric bootstrap confidence intervals."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
DEFAULT_MODELS = (
    "google/gemini-helium",
    "openai/gpt-6.3-astra",
    "openai/gpt-6-luna",
    "anthropic/claude-haiku-5.5",
)
PI_READONLY_TOOLS = "read,grep,find,ls"
THINKING_LEVEL_ALIASES: Mapping[str, str] = {
    "none": "off",
    "off": "off",
    "minimal": "minimal",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
}
EXCLUDED_DISCOVERY_DIRS = frozenset(
    {".git", ".github", ".venv", "venv", "node_modules", "dist", "build", "__pycache__", ".pytest_cache"}
)
SYSTEM_RO_BINDS = ("/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt", "/run/systemd/resolve")
PASSTHROUGH_NETWORK_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "NODE_EXTRA_CA_CERTS",
)
JAIL_WORKSPACE = "/workspace"
JAIL_PI_AGENT_DIR = "/tmp/pi-agent"


@dataclass(frozen=True)
class RetrievalQuery:
    """One documentation retrieval test case authored and owned via the ``docs-benchmark`` skill."""

    query_id: str
    gold_pages: tuple[str, ...]
    question: str
    choices: tuple[str, ...]
    gold_choice: str


@dataclass(frozen=True)
class EpisodeRecord:
    """Telemetry from one sandboxed ``pi`` retrieval episode on one (model, revision, query, repetition)."""

    model: str
    revision: str
    query_id: str
    rep: int
    wall_seconds: float
    turns: int
    tool_calls: int
    grep_calls: int
    read_calls: int
    list_calls: int
    input_tokens: int
    output_tokens: int
    thinking_chars: int
    relative_file: str
    page_hit: int
    choice: str
    gold_choice: str
    answer_accurate: int
    passage: str
    error: str = ""


def require_openrouter_api_key(environ: Mapping[str, str] | None = None) -> str:
    """Return ``OPENROUTER_API_KEY`` from ``environ`` (default ``os.environ``) or exit with status 2."""
    env = os.environ if environ is None else environ
    key = env.get(OPENROUTER_API_KEY_ENV, "").strip()
    if not key:
        raise SystemExit(
            f"error: {OPENROUTER_API_KEY_ENV} is unset or empty; configure it in GitHub repository secrets."
        )
    return key


def normalize_thinking_level(raw_level: str) -> str:
    """Map CLI thinking/reasoning-effort values onto ``pi --thinking`` levels."""
    key = raw_level.strip().lower()
    if key not in THINKING_LEVEL_ALIASES:
        allowed = ", ".join(THINKING_LEVEL_ALIASES)
        raise ValueError(f"unsupported thinking level {raw_level!r}; expected one of: {allowed}")
    return THINKING_LEVEL_ALIASES[key]


def require_executable(name: str, explicit_path: str | None = None) -> str:
    """Resolve executable ``name`` (or ``explicit_path``) on ``PATH`` or exit loud."""
    candidate = explicit_path.strip() if explicit_path else ""
    resolved = shutil.which(candidate) if candidate else shutil.which(name)
    if not resolved and candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
        resolved = str(Path(candidate).resolve())
    if not resolved:
        raise SystemExit(f"error: required executable {candidate or name!r} was not found on PATH.")
    return str(Path(resolved).resolve())


def resolve_doc_paths(repo_root: Path, raw_doc_paths: Sequence[str]) -> tuple[str, ...]:
    """Resolve user-supplied doc roots or auto-discover Markdown roots inside ``repo_root``."""
    tokens = [part for item in raw_doc_paths for part in item.replace(",", " ").split() if part.strip()]
    if tokens and tokens != ["auto"]:
        return tuple(dict.fromkeys(tokens))

    discovered: list[str] = []
    if (repo_root / "README.md").is_file():
        discovered.append("README.md")
    preferred = ("docs", "doc", "agent-docs", "human-docs", "documentation", "guides")
    for name in preferred:
        cand = repo_root / name
        if cand.is_dir() and any(cand.rglob("*.md")):
            discovered.append(name)
    if len(discovered) > (1 if "README.md" in discovered else 0):
        return tuple(discovered)

    for entry in sorted(repo_root.iterdir()):
        if entry.name.startswith(".") or entry.name in EXCLUDED_DISCOVERY_DIRS:
            continue
        is_top_md = entry.is_file() and entry.suffix.lower() == ".md" and entry.name not in discovered
        if is_top_md or (entry.is_dir() and any(entry.rglob("*.md"))):
            discovered.append(entry.name)
    if not discovered:
        raise ValueError(f"no markdown files discovered under {repo_root}")
    return tuple(discovered)


def resolve_sandboxed_path(corpus_root: Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` inside ``corpus_root``, rejecting any path that escapes the corpus."""
    root = corpus_root.resolve()
    cleaned = relative_path.strip().lstrip("/")
    candidate = (root / cleaned).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"path escapes corpus root: {relative_path!r}")
    return candidate


def create_corpus_snapshot(repo_root: Path, ref: str, doc_paths: Sequence[str], dest_dir: Path) -> None:
    """Materialize only ``doc_paths`` Markdown files from ``worktree`` or git ``ref`` into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if ref == "worktree":
        for entry in doc_paths:
            src = repo_root / entry
            if src.is_file() and src.suffix.lower() == ".md":
                out = dest_dir / entry
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out)
            elif src.is_dir():
                for md in sorted(src.rglob("*.md")):
                    if any(part in EXCLUDED_DISCOVERY_DIRS for part in md.relative_to(repo_root).parts):
                        continue
                    rel = md.relative_to(repo_root)
                    out = dest_dir / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(md, out)
        return

    listed = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", ref, "--", *doc_paths],
        text=True,
    ).splitlines()
    for rel_str in listed:
        if not rel_str.lower().endswith(".md"):
            continue
        blob = subprocess.check_output(["git", "-C", str(repo_root), "show", f"{ref}:{rel_str}"])
        out = dest_dir / rel_str
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)


def validate_query_dict(
    obj: Mapping[str, Any],
    *,
    fallback_id: str,
    corpus_root: Path | None = None,
) -> RetrievalQuery:
    """Validate one raw query mapping, optionally checking that every ``gold_pages`` entry exists in ``corpus_root``."""
    qid = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(obj.get("query_id") or fallback_id).strip()).strip("_") or fallback_id
    raw_pages = obj.get("gold_pages") or []
    pages = tuple(dict.fromkeys(str(p).strip().lstrip("/") for p in raw_pages if str(p).strip().lstrip("/")))
    if not pages:
        raise ValueError(f"query {qid!r} lists no gold_pages")
    if corpus_root is not None:
        missing = [p for p in pages if not resolve_sandboxed_path(corpus_root, p).is_file()]
        if missing:
            raise ValueError(f"query {qid!r} gold_pages not found in documentation snapshot: {missing}")

    question = str(obj.get("question") or "").strip()
    if len(question) < 15:
        raise ValueError(f"query {qid!r} has an empty or too-short question")
    raw_choices = obj.get("choices") or []
    choices = tuple(dict.fromkeys(str(c).strip() for c in raw_choices if str(c).strip()))
    if len(choices) < 2:
        raise ValueError(f"query {qid!r} must provide at least 2 distinct choices")
    gold_choice = str(obj.get("gold_choice") or "").strip()
    if gold_choice not in choices:
        raise ValueError(f"query {qid!r} gold_choice {gold_choice!r} is not in choices {choices}")
    return RetrievalQuery(
        query_id=qid,
        gold_pages=pages,
        question=question,
        choices=choices,
        gold_choice=gold_choice,
    )


def load_queries_file(path: Path, *, corpus_root: Path | None = None) -> list[RetrievalQuery]:
    """Load and validate ``RetrievalQuery`` items from a JSON file authored in an agent harness."""
    if not path.is_file():
        raise ValueError(f"queries file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["queries"] if isinstance(raw, Mapping) and "queries" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} must contain a non-empty JSON list of query objects")
    out: list[RetrievalQuery] = []
    seen_ids: set[str] = set()
    for idx, obj in enumerate(items, 1):
        if not isinstance(obj, Mapping):
            raise ValueError(f"{path} entry #{idx} is not a JSON object")
        query = validate_query_dict(obj, fallback_id=f"q_{idx:02d}", corpus_root=corpus_root)
        if query.query_id in seen_ids:
            raise ValueError(f"duplicate query_id {query.query_id!r} in {path}")
        seen_ids.add(query.query_id)
        out.append(query)
    return out


def write_pi_models_config(
    agent_dir: Path,
    models: Sequence[str],
    *,
    base_url: str = OPENROUTER_BASE_URL,
) -> Path:
    """Write ``$PI_CODING_AGENT_DIR/models.json`` so any OpenRouter model slug resolves in ``pi``."""
    agent_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "providers": {
            "openrouter": {
                "baseUrl": base_url,
                "api": "openai-completions",
                "models": [
                    {
                        "id": slug,
                        "name": slug,
                        "api": "openai-completions",
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": 200000,
                        "maxTokens": 16384,
                        "compat": {"thinkingFormat": "openrouter"},
                    }
                    for slug in models
                ],
            }
        }
    }
    models_path = agent_dir / "models.json"
    models_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return models_path


def _extra_runtime_prefixes(pi_bin: str) -> tuple[str, ...]:
    """Identify read-only install prefixes outside standard system dirs needed to run ``pi`` and ``node``."""
    covered = ("/usr/", "/bin/", "/sbin/", "/lib/", "/lib64/", "/opt/")
    prefixes: list[str] = []
    candidates = [pi_bin]
    node_bin = shutil.which("node")
    if node_bin:
        candidates.append(node_bin)
    rg_bin = shutil.which("rg")
    if rg_bin:
        candidates.append(rg_bin)
    try:
        with Path(pi_bin).open("rb") as fh:
            first_line = fh.readline(256)
        if first_line.startswith(b"#!"):
            shebang_tokens = first_line[2:].decode("utf-8", errors="ignore").strip().split()
            if shebang_tokens and Path(shebang_tokens[0]).is_file():
                candidates.append(shebang_tokens[0])
    except OSError:
        pass

    for raw in candidates:
        resolved = Path(raw).resolve()
        # Climb from <prefix>/lib/node_modules/... or <prefix>/bin/<exe> to <prefix>.
        parts = resolved.parts
        if "node_modules" in parts:
            idx = parts.index("node_modules")
            prefix = Path(*parts[: max(2, idx - 1)])
        else:
            prefix = resolved.parent.parent if len(parts) > 3 else resolved.parent
        prefix_str = str(prefix)
        if not any((prefix_str + "/").startswith(sys_root) for sys_root in covered) and prefix_str not in prefixes:
            prefixes.append(prefix_str)
    return tuple(prefixes)


def build_pi_prompt(query: RetrievalQuery) -> str:
    """Construct the retrieval prompt executed by ``pi`` inside the read-only ``/workspace`` doc jail."""
    choices_json = json.dumps(list(query.choices))
    return (
        "You are benchmarking documentation search inside a read-only Markdown snapshot mounted at .\n"
        "Use `grep`, `find`, `ls`, and `read` to locate the exact Markdown page and passage answering the "
        "question below. Always read the relevant passage before answering.\n\n"
        f"Question: {query.question}\n"
        f"Allowed `choice` values: {choices_json}\n\n"
        "Respond with ONLY a single JSON object (no markdown fences or extra prose) with these exact keys:\n"
        '{"relative_file": "<markdown path relative to workspace root>", '
        '"passage": "<verbatim 1-4 sentence quote from that file>", '
        '"choice": "<one exact string from Allowed choice values>"}'
    )


def build_sandboxed_pi_command(
    *,
    pi_bin: str,
    bwrap_bin: str | None,
    sandbox_mode: str,
    pi_agent_dir: Path,
    corpus_root: Path,
    model: str,
    thinking_level: str,
    prompt: str,
    api_key: str,
) -> tuple[list[str], dict[str, str], Path]:
    """Assemble the ``bwrap`` + ``pi --mode json`` command, environment, and host working directory."""
    pi_args = [
        pi_bin,
        "--provider",
        "openrouter",
        "--model",
        model,
        "--thinking",
        thinking_level,
        "--tools",
        PI_READONLY_TOOLS,
        "--mode",
        "json",
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-context-files",
        "--offline",
        "-p",
        prompt,
    ]

    bin_dirs = [str(Path(pi_bin).resolve().parent)]
    for tool_name in ("node", "rg", "grep", "find"):
        found = shutil.which(tool_name)
        if found:
            parent = str(Path(found).resolve().parent)
            if parent not in bin_dirs:
                bin_dirs.append(parent)
    for std_dir in ("/usr/local/bin", "/usr/bin", "/bin"):
        if std_dir not in bin_dirs:
            bin_dirs.append(std_dir)
    safe_path = ":".join(bin_dirs)

    if sandbox_mode == "none":
        env = {
            "PATH": safe_path,
            "HOME": str(pi_agent_dir),
            "TMPDIR": tempfile.gettempdir(),
            "PI_CODING_AGENT_DIR": str(pi_agent_dir.resolve()),
            OPENROUTER_API_KEY_ENV: api_key,
            "NO_COLOR": "1",
        }
        return pi_args, env, corpus_root.resolve()

    if sandbox_mode != "bwrap" or not bwrap_bin:
        raise ValueError(f"unsupported sandbox_mode {sandbox_mode!r} or missing bwrap binary")

    cmd: list[str] = [bwrap_bin, "--clearenv"]
    for sys_dir in SYSTEM_RO_BINDS:
        cmd.extend(["--ro-bind-try", sys_dir, sys_dir])
    resolv_conf = Path("/etc/resolv.conf")
    if resolv_conf.is_symlink():
        resolved_dns = str(resolv_conf.resolve())
        cmd.extend(["--ro-bind-try", resolved_dns, resolved_dns])
    cmd.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/home",
            "--tmpfs",
            "/root",
        ]
    )
    for extra_prefix in _extra_runtime_prefixes(pi_bin):
        cmd.extend(["--ro-bind", extra_prefix, extra_prefix])
    cmd.extend(
        [
            "--ro-bind",
            str(pi_agent_dir.resolve()),
            JAIL_PI_AGENT_DIR,
            "--ro-bind",
            str(corpus_root.resolve()),
            JAIL_WORKSPACE,
            "--chdir",
            JAIL_WORKSPACE,
            "--setenv",
            "PATH",
            safe_path,
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PI_CODING_AGENT_DIR",
            JAIL_PI_AGENT_DIR,
            "--setenv",
            OPENROUTER_API_KEY_ENV,
            api_key,
            "--setenv",
            "NO_COLOR",
            "1",
        ]
    )
    for net_var in PASSTHROUGH_NETWORK_ENV_VARS:
        val = os.environ.get(net_var)
        if val:
            cmd.extend(["--setenv", net_var, val])
    cmd.extend(
        [
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            *pi_args,
        ]
    )
    return cmd, {"PATH": safe_path}, corpus_root.resolve()


def probe_bwrap_pi_sandbox(*, bwrap_bin: str, pi_bin: str, pi_agent_dir: Path, corpus_root: Path) -> None:
    """Verify once before parallel runs that ``bwrap`` can create namespaces and invoke ``pi --version``."""
    cmd, env, cwd = build_sandboxed_pi_command(
        pi_bin=pi_bin,
        bwrap_bin=bwrap_bin,
        sandbox_mode="bwrap",
        pi_agent_dir=pi_agent_dir,
        corpus_root=corpus_root,
        model="probe",
        thinking_level="off",
        prompt="probe",
        api_key="probe",
    )
    pi_idx = cmd.index(pi_bin)
    probe_cmd = [*cmd[:pi_idx], pi_bin, "--version"]
    proc = subprocess.run(probe_cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=15, check=False)
    if proc.returncode != 0:
        stderr = (proc.stderr or proc.stdout).strip()
        raise SystemExit(
            f"error: bubblewrap sandbox probe failed (exit {proc.returncode}): {stderr}\n"
            "On Ubuntu 24.04+ runners, ensure bubblewrap is installed and unprivileged user namespaces are enabled "
            "(sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0)."
        )


def _normalize_relative_doc_path(raw_path: str) -> str:
    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned.startswith(f"{JAIL_WORKSPACE}/"):
        cleaned = cleaned[len(JAIL_WORKSPACE) + 1 :]
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def extract_submitted_answer(text: str) -> dict[str, Any] | None:
    """Extract the final JSON answer object ``{"relative_file", "passage", "choice"}`` from assistant text."""
    stripped = text.strip()
    if not stripped:
        return None
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    if fence_match:
        try:
            candidate = json.loads(fence_match.group(1))
            if isinstance(candidate, dict) and ("choice" in candidate or "relative_file" in candidate):
                return candidate
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    for match in re.finditer(r"\{", stripped):
        try:
            obj, _ = decoder.raw_decode(stripped[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("choice" in obj or "relative_file" in obj):
            best = obj
    return best


def parse_pi_jsonl_stream(stdout: str) -> dict[str, Any]:
    """Parse ``pi --mode json`` JSONL output into turns, tool-call counts, token usage, thinking length and answer."""
    events: list[Mapping[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            events.append(parsed)

    agent_end = next((ev for ev in reversed(events) if ev.get("type") == "agent_end"), None)
    if agent_end is not None and isinstance(agent_end.get("messages"), list):
        messages = [m for m in agent_end["messages"] if isinstance(m, Mapping)]
    else:
        messages = [
            ev["message"]
            for ev in events
            if ev.get("type") == "message_end" and isinstance(ev.get("message"), Mapping)
        ]

    assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
    turns = len(assistant_msgs)
    input_tokens = 0
    output_tokens = 0
    thinking_chars = 0
    grep_calls = 0
    read_calls = 0
    list_calls = 0
    other_tool_calls = 0
    text_chunks: list[str] = []
    api_errors: list[str] = []

    for msg in assistant_msgs:
        usage = msg.get("usage")
        if isinstance(usage, Mapping):
            input_tokens += (
                int(usage.get("input") or 0) + int(usage.get("cacheRead") or 0) + int(usage.get("cacheWrite") or 0)
            )
            output_tokens += int(usage.get("output") or 0)

        if msg.get("stopReason") in {"error", "aborted"} and msg.get("errorMessage"):
            api_errors.append(str(msg["errorMessage"]))

        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            btype = block.get("type")
            if btype == "thinking":
                thinking_chars += len(str(block.get("thinking") or ""))
            elif btype == "toolCall":
                tname = str(block.get("name") or "")
                if tname == "grep":
                    grep_calls += 1
                elif tname == "read":
                    read_calls += 1
                elif tname in {"find", "ls"}:
                    list_calls += 1
                else:
                    other_tool_calls += 1
            elif btype == "text":
                txt = str(block.get("text") or "").strip()
                if txt:
                    text_chunks.append(txt)

    submitted: dict[str, Any] | None = None
    for chunk in reversed(text_chunks):
        submitted = extract_submitted_answer(chunk)
        if submitted is not None:
            break

    return {
        "turns": turns,
        "tool_calls": grep_calls + read_calls + list_calls + other_tool_calls,
        "grep_calls": grep_calls,
        "read_calls": read_calls,
        "list_calls": list_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "thinking_chars": thinking_chars,
        "submitted": submitted,
        "error": "; ".join(api_errors),
    }


def run_retrieval_episode(
    *,
    model: str,
    revision: str,
    corpus_root: Path,
    query: RetrievalQuery,
    rep: int,
    thinking_level: str,
    pi_bin: str,
    bwrap_bin: str | None,
    sandbox_mode: str,
    pi_agent_dir: Path,
    api_key: str,
    timeout_seconds: float = 180.0,
) -> EpisodeRecord:
    """Execute one retrieval episode inside sandboxed ``pi`` and record reasoning length, tool calls and accuracy."""
    prompt = build_pi_prompt(query)
    cmd, env, cwd = build_sandboxed_pi_command(
        pi_bin=pi_bin,
        bwrap_bin=bwrap_bin,
        sandbox_mode=sandbox_mode,
        pi_agent_dir=pi_agent_dir,
        corpus_root=corpus_root,
        model=model,
        thinking_level=thinking_level,
        prompt=prompt,
        api_key=api_key,
    )

    t0 = time.perf_counter()
    stdout = ""
    stderr = ""
    proc_err = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        stdout = proc.stdout
        stderr = proc.stderr.strip()
        if proc.returncode != 0:
            proc_err = f"pi exited {proc.returncode}: {stderr[:240]}"
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout) or ""
        proc_err = f"pi episode timed out after {timeout_seconds:.0f}s"
    except Exception as exc:
        proc_err = str(exc)

    wall_seconds = round(time.perf_counter() - t0, 4)
    parsed = parse_pi_jsonl_stream(stdout)
    submitted = parsed["submitted"]
    error_parts = [p for p in (proc_err, parsed["error"]) if p]
    if submitted is None and not error_parts:
        hint = stderr[:180] if stderr else "no JSON answer object found in pi output"
        error_parts.append(hint)

    rel_file = _normalize_relative_doc_path(str((submitted or {}).get("relative_file") or ""))
    choice = str((submitted or {}).get("choice") or "").strip()
    passage = str((submitted or {}).get("passage") or "").strip()[:400]

    return EpisodeRecord(
        model=model,
        revision=revision,
        query_id=query.query_id,
        rep=rep,
        wall_seconds=wall_seconds,
        turns=int(parsed["turns"]),
        tool_calls=int(parsed["tool_calls"]),
        grep_calls=int(parsed["grep_calls"]),
        read_calls=int(parsed["read_calls"]),
        list_calls=int(parsed["list_calls"]),
        input_tokens=int(parsed["input_tokens"]),
        output_tokens=int(parsed["output_tokens"]),
        thinking_chars=int(parsed["thinking_chars"]),
        relative_file=rel_file,
        page_hit=int(rel_file in query.gold_pages),
        choice=choice,
        gold_choice=query.gold_choice,
        answer_accurate=int(choice == query.gold_choice),
        passage=passage,
        error="; ".join(error_parts),
    )


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 10000, seed: int = 42) -> dict[str, float]:
    """Non-parametric mean and 95% percentile bootstrap CI over ``values``."""
    if not values:
        return {"mean": 0.0, "median": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = random.Random(seed)
    n = len(values)
    obs_mean = statistics.mean(values)
    obs_med = statistics.median(values)
    means = sorted(statistics.mean(values[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return {
        "mean": round(obs_mean, 3),
        "median": round(obs_med, 3),
        "ci95_low": round(_percentile(means, 0.025), 3),
        "ci95_high": round(_percentile(means, 0.975), 3),
    }


def paired_bootstrap_diff(
    pairs: Sequence[tuple[float, float]],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap difference ``mean(a - b)`` with 95% CI and two-sided p-value."""
    if not pairs:
        return {"diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_value": 1.0}
    diffs = [a - b for a, b in pairs]
    rng = random.Random(seed)
    n = len(diffs)
    obs = statistics.mean(diffs)
    boot = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    p_le = sum(1 for d in boot if d <= 0.0) / n_boot
    p_ge = sum(1 for d in boot if d >= 0.0) / n_boot
    return {
        "diff": round(obs, 3),
        "ci95_low": round(_percentile(boot, 0.025), 3),
        "ci95_high": round(_percentile(boot, 0.975), 3),
        "p_value": round(min(1.0, 2.0 * min(p_le, p_ge)), 4),
    }


def evaluate_ci_gate(
    cells: Mapping[str, Mapping[str, Any]],
    revision_comparisons: Sequence[Mapping[str, Any]],
    *,
    target_revision: str,
    min_accuracy: float = 0.0,
    max_accuracy_drop: float | None = None,
) -> dict[str, Any]:
    """Check live CI pass/fail thresholds against ``target_revision`` cells and ``head - base`` deltas."""
    failures: list[str] = []
    target_cells = [cell for cell in cells.values() if cell["revision"] == target_revision]
    if not target_cells:
        failures.append(f"no benchmark episodes recorded for target revision {target_revision!r}")

    for cell in target_cells:
        episodes = int(cell["episodes"])
        errors = int(cell["errors"])
        model = cell["model"]
        if episodes == 0 or errors == episodes:
            failures.append(f"{model}@{target_revision}: all {episodes} episodes failed with harness/API errors")
            continue
        acc = float(cell["metrics"]["answer_acc_pct"]["mean"])
        if min_accuracy > 0.0 and acc < min_accuracy:
            failures.append(
                f"{model}@{target_revision}: answer accuracy {acc:.1f}% < min-accuracy {min_accuracy:.1f}%"
            )

    if max_accuracy_drop is not None:
        for comp in revision_comparisons:
            if comp["candidate_revision"] != target_revision:
                continue
            delta_acc = float(comp["deltas"]["answer_acc_pct"]["diff"])
            if -delta_acc > max_accuracy_drop:
                failures.append(
                    f"{comp['model']} ({comp['candidate_revision']} - {comp['base_revision']}): "
                    f"answer accuracy changed by {delta_acc:+.1f} pp (exceeds max drop {max_accuracy_drop:.1f} pp)"
                )

    return {
        "passed": not failures,
        "target_revision": target_revision,
        "min_accuracy": min_accuracy,
        "max_accuracy_drop": max_accuracy_drop,
        "failures": failures,
    }


def build_summary_report(
    records: Sequence[EpisodeRecord],
    models: Sequence[str],
    revisions: Sequence[str],
    queries: Sequence[RetrievalQuery],
    *,
    sandbox_mode: str = "bwrap",
    n_boot: int = 10000,
    min_accuracy: float = 0.0,
    max_accuracy_drop: float | None = None,
) -> dict[str, Any]:
    """Aggregate per-(model, revision) bootstrap metrics, cross-model comparisons, revision deltas and CI gate."""
    by_cell: dict[tuple[str, str], dict[tuple[str, int], EpisodeRecord]] = defaultdict(dict)
    for rec in records:
        by_cell[(rec.model, rec.revision)][(rec.query_id, rec.rep)] = rec

    metrics: dict[str, Callable[[EpisodeRecord], float]] = {
        "wall_seconds": lambda r: r.wall_seconds,
        "turns": lambda r: float(r.turns),
        "tool_calls": lambda r: float(r.tool_calls),
        "grep_calls": lambda r: float(r.grep_calls),
        "read_calls": lambda r: float(r.read_calls),
        "list_calls": lambda r: float(r.list_calls),
        "input_tokens": lambda r: float(r.input_tokens),
        "output_tokens": lambda r: float(r.output_tokens),
        "thinking_chars": lambda r: float(r.thinking_chars),
        "page_hit_pct": lambda r: 100.0 * r.page_hit,
        "answer_acc_pct": lambda r: 100.0 * r.answer_accurate,
    }

    cells: dict[str, dict[str, Any]] = {}
    for model in models:
        for rev in revisions:
            key = f"{model}@{rev}"
            recs = [by_cell[(model, rev)][k] for k in sorted(by_cell[(model, rev)])]
            cells[key] = {
                "model": model,
                "revision": rev,
                "episodes": len(recs),
                "errors": sum(1 for r in recs if r.error),
                "metrics": {
                    m_name: bootstrap_ci([m_fn(r) for r in recs], n_boot=n_boot) for m_name, m_fn in metrics.items()
                },
            }

    model_comparisons: list[dict[str, Any]] = []
    if len(models) >= 2:
        ref_model = models[0]
        for rev in revisions:
            ref_map = by_cell[(ref_model, rev)]
            for cand_model in models[1:]:
                cand_map = by_cell[(cand_model, rev)]
                shared = sorted(set(ref_map) & set(cand_map))
                model_comparisons.append(
                    {
                        "revision": rev,
                        "candidate": cand_model,
                        "reference": ref_model,
                        "shared_trials": len(shared),
                        "deltas": {
                            m_name: paired_bootstrap_diff(
                                [(m_fn(cand_map[k]), m_fn(ref_map[k])) for k in shared],
                                n_boot=n_boot,
                            )
                            for m_name, m_fn in metrics.items()
                        },
                    }
                )

    revision_comparisons: list[dict[str, Any]] = []
    if len(revisions) >= 2:
        base_rev = revisions[0]
        for cand_rev in revisions[1:]:
            for model in models:
                base_map = by_cell[(model, base_rev)]
                cand_map = by_cell[(model, cand_rev)]
                shared = sorted(set(base_map) & set(cand_map))
                revision_comparisons.append(
                    {
                        "model": model,
                        "candidate_revision": cand_rev,
                        "base_revision": base_rev,
                        "shared_trials": len(shared),
                        "deltas": {
                            m_name: paired_bootstrap_diff(
                                [(m_fn(cand_map[k]), m_fn(base_map[k])) for k in shared],
                                n_boot=n_boot,
                            )
                            for m_name, m_fn in metrics.items()
                        },
                    }
                )

    gate = evaluate_ci_gate(
        cells,
        revision_comparisons,
        target_revision=revisions[-1],
        min_accuracy=min_accuracy,
        max_accuracy_drop=max_accuracy_drop,
    )

    return {
        "harness": "pi",
        "sandbox": sandbox_mode,
        "models": list(models),
        "revisions": list(revisions),
        "bootstrap_samples": n_boot,
        "gate": gate,
        "queries": [asdict(q) for q in queries],
        "cells": cells,
        "model_comparisons": model_comparisons,
        "revision_comparisons": revision_comparisons,
        "records": [asdict(r) for r in records],
    }


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Format ``summary`` as a GitHub-Flavored Markdown report suitable for ``GITHUB_STEP_SUMMARY``."""
    queries = summary.get("queries") or []
    gate = summary["gate"]
    gate_badge = "PASS" if gate["passed"] else "FAIL"
    header = (
        "| Model | Revision | Thinking Chars (95% CI) | Output Tok (95% CI) "
        "| Tool Calls (`grep`/`read`/`find+ls`) | Time s (95% CI) | Page Hit | Answer Acc |"
    )
    lines = [
        "## Agentic Docs Retrieval Benchmark (`pi` + `bwrap` Sandbox)",
        "",
        (
            f"Gate: **{gate_badge}** · Harness: `{summary.get('harness', 'pi')}` (`{summary.get('sandbox', 'bwrap')}`) "
            f"· Queries: `{len(queries)}` · Bootstrap resamples: `{summary['bootstrap_samples']}`"
        ),
        "",
        "### Reasoning Length, Tool Calls, Latency & Accuracy",
        "",
        header,
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in summary["cells"].values():
        m = cell["metrics"]
        th = m["thinking_chars"]
        ot = m["output_tokens"]
        tc = m["tool_calls"]
        gc = m["grep_calls"]
        rd = m["read_calls"]
        ls = m["list_calls"]
        ws = m["wall_seconds"]
        ph = m["page_hit_pct"]
        ac = m["answer_acc_pct"]
        lines.append(
            f"| `{cell['model']}` | `{cell['revision']}` "
            f"| {th['mean']:.0f} (`[{th['ci95_low']:.0f}, {th['ci95_high']:.0f}]`) "
            f"| {ot['mean']:.0f} (`[{ot['ci95_low']:.0f}, {ot['ci95_high']:.0f}]`) "
            f"| {tc['mean']:.2f} (`{gc['mean']:.1f}`/`{rd['mean']:.1f}`/`{ls['mean']:.1f}`) "
            f"| {ws['mean']:.2f}s (`[{ws['ci95_low']:.2f}, {ws['ci95_high']:.2f}]`) "
            f"| {ph['mean']:.1f}% "
            f"| {ac['mean']:.1f}% |"
        )

    if summary["model_comparisons"]:
        comp_hdr = (
            "| Revision | Candidate vs. Reference | Δ Thinking Chars | Δ Output Tok "
            "| Δ Tool Calls | Δ Time (s) | Δ Answer Acc |"
        )
        lines.extend(
            [
                "",
                "### Paired Cross-Model Comparison (Reasoning Length & Tool Calls)",
                "",
                comp_hdr,
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for comp in summary["model_comparisons"]:
            d = comp["deltas"]
            lines.append(
                f"| `{comp['revision']}` | `{comp['candidate']}` − `{comp['reference']}` "
                f"| {d['thinking_chars']['diff']:+.0f} (`p={d['thinking_chars']['p_value']:.3f}`) "
                f"| {d['output_tokens']['diff']:+.0f} (`p={d['output_tokens']['p_value']:.3f}`) "
                f"| {d['tool_calls']['diff']:+.2f} (`p={d['tool_calls']['p_value']:.3f}`) "
                f"| {d['wall_seconds']['diff']:+.2f}s (`p={d['wall_seconds']['p_value']:.3f}`) "
                f"| {d['answer_acc_pct']['diff']:+.1f} pp (`p={d['answer_acc_pct']['p_value']:.3f}`) |"
            )

    if summary["revision_comparisons"]:
        rev_hdr = "| Model | Revisions | Δ Thinking Chars | Δ Output Tok | Δ Tool Calls | Δ Time (s) | Δ Answer Acc |"
        lines.extend(
            [
                "",
                "### Paired Revision Comparison (`head - base` per Model)",
                "",
                rev_hdr,
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for comp in summary["revision_comparisons"]:
            d = comp["deltas"]
            lines.append(
                f"| `{comp['model']}` | `{comp['candidate_revision']}` − `{comp['base_revision']}` "
                f"| {d['thinking_chars']['diff']:+.0f} (`p={d['thinking_chars']['p_value']:.3f}`) "
                f"| {d['output_tokens']['diff']:+.0f} (`p={d['output_tokens']['p_value']:.3f}`) "
                f"| {d['tool_calls']['diff']:+.2f} (`p={d['tool_calls']['p_value']:.3f}`) "
                f"| {d['wall_seconds']['diff']:+.2f}s (`p={d['wall_seconds']['p_value']:.3f}`) "
                f"| {d['answer_acc_pct']['diff']:+.1f} pp (`p={d['answer_acc_pct']['p_value']:.3f}`) |"
            )

    if gate["failures"]:
        lines.extend(["", "### CI Gate Failures", ""])
        for failure in gate["failures"]:
            lines.append(f"- {failure}")

    return "\n".join(lines) + "\n"


def parse_revision_specs(specs: Sequence[str]) -> list[tuple[str, str]]:
    """Parse ``label=git_ref`` or bare ``git_ref`` revision arguments."""
    parsed: list[tuple[str, str]] = []
    for item in specs:
        token = item.strip()
        if not token:
            continue
        if "=" in token:
            label, ref = token.split("=", 1)
            parsed.append((label.strip(), ref.strip()))
        else:
            parsed.append((token, token))
    if not parsed:
        raise ValueError("at least one revision must be provided")
    return parsed


def parse_model_list(raw_models: str) -> list[str]:
    """Parse a comma-separated model list into distinct non-empty OpenRouter model slugs."""
    models = list(dict.fromkeys(m.strip() for m in raw_models.split(",") if m.strip()))
    if not models:
        raise ValueError("--models must name at least one OpenRouter model")
    return models


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."), help="Target git repository or directory root.")
    parser.add_argument(
        "--doc-paths",
        nargs="+",
        default=["auto"],
        help="Doc files/directories relative to --repo-root, or 'auto' to discover markdown roots.",
    )
    parser.add_argument(
        "--queries-file",
        type=Path,
        required=True,
        help="JSON test-case file authored and owned via the docs-benchmark skill.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate --queries-file against the documentation snapshot and exit without running pi.",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated OpenRouter model IDs to benchmark inside pi.",
    )
    parser.add_argument(
        "--revisions",
        nargs="+",
        default=["head=worktree"],
        help="One or more 'label=git_ref' specs (use 'worktree' for current checkout).",
    )
    parser.add_argument("--repetitions", type=int, default=2, help="Repeated runs per (model, revision, query).")
    parser.add_argument("--max-queries", type=int, default=0, help="Cap total queries evaluated (0 = all).")
    parser.add_argument(
        "--thinking",
        "--reasoning-effort",
        dest="thinking",
        choices=tuple(THINKING_LEVEL_ALIASES),
        default="medium",
        help="Thinking level passed to `pi --thinking` (none/off, minimal, low, medium, high, xhigh).",
    )
    parser.add_argument(
        "--sandbox",
        choices=("bwrap", "none"),
        default="bwrap",
        help="Filesystem/namespace isolation around `pi` (default: bwrap).",
    )
    parser.add_argument("--pi-bin", default=None, help="Explicit path to the `pi` CLI binary.")
    parser.add_argument("--bwrap-bin", default=None, help="Explicit path to the `bwrap` binary.")
    parser.add_argument(
        "--openrouter-base-url",
        default=OPENROUTER_BASE_URL,
        help="OpenRouter API base URL written into the isolated pi models.json.",
    )
    parser.add_argument("--episode-timeout", type=float, default=180.0, help="Per-episode timeout in seconds.")
    parser.add_argument("--concurrency", type=int, default=6, help="Concurrent sandboxed `pi` episodes.")
    parser.add_argument("--bootstrap-samples", type=int, default=10000, help="Bootstrap resamples for 95%% CIs.")
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.0,
        help="Minimum required answer accuracy %% per model on the target revision (0 disables).",
    )
    parser.add_argument(
        "--max-accuracy-drop",
        type=float,
        default=None,
        help="Maximum allowed accuracy drop in percentage points from base to target revision.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Path to write full JSON results.")
    parser.add_argument("--output-markdown", type=Path, default=None, help="Path to write Markdown summary.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    doc_paths = resolve_doc_paths(repo_root, args.doc_paths)
    rev_specs = parse_revision_specs(args.revisions)

    with tempfile.TemporaryDirectory(prefix="docs-bench-") as tmp_root:
        tmp_path = Path(tmp_root)
        corpus_dirs: dict[str, Path] = {}
        for idx, (label, ref) in enumerate(rev_specs):
            blind_dir = tmp_path / f"v{idx}"
            create_corpus_snapshot(repo_root, ref, doc_paths, blind_dir)
            corpus_dirs[label] = blind_dir

        rev_labels = [label for label, _ in rev_specs]
        target_corpus = corpus_dirs[rev_labels[-1]]
        queries = load_queries_file(args.queries_file, corpus_root=target_corpus)

        if args.validate_only:
            sys.stdout.write(f"OK: validated {len(queries)} queries in {args.queries_file}\n")
            return 0

        api_key = require_openrouter_api_key()
        thinking_level = normalize_thinking_level(args.thinking)
        pi_bin = require_executable("pi", args.pi_bin)
        bwrap_bin = require_executable("bwrap", args.bwrap_bin) if args.sandbox == "bwrap" else None
        models = parse_model_list(args.models)
        if args.repetitions < 1:
            raise SystemExit("error: --repetitions must be >= 1")
        if args.max_queries > 0:
            queries = queries[: args.max_queries]

        pi_agent_dir = tmp_path / "pi-agent"
        write_pi_models_config(pi_agent_dir, models, base_url=args.openrouter_base_url)
        if bwrap_bin is not None:
            probe_bwrap_pi_sandbox(
                bwrap_bin=bwrap_bin,
                pi_bin=pi_bin,
                pi_agent_dir=pi_agent_dir,
                corpus_root=target_corpus,
            )

        rng = random.Random(20261225)
        jobs: list[tuple[str, str, RetrievalQuery, int]] = []
        for rep in range(1, args.repetitions + 1):
            for query in queries:
                cohort = [(model, label) for model in models for label in rev_labels]
                rng.shuffle(cohort)
                for model, label in cohort:
                    jobs.append((model, label, query, rep))

        def run_job(job: tuple[str, str, RetrievalQuery, int]) -> EpisodeRecord:
            model, rev_label, query, rep = job
            return run_retrieval_episode(
                model=model,
                revision=rev_label,
                corpus_root=corpus_dirs[rev_label],
                query=query,
                rep=rep,
                thinking_level=thinking_level,
                pi_bin=pi_bin,
                bwrap_bin=bwrap_bin,
                sandbox_mode=args.sandbox,
                pi_agent_dir=pi_agent_dir,
                api_key=api_key,
                timeout_seconds=args.episode_timeout,
            )

        records: list[EpisodeRecord] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futures = [pool.submit(run_job, job) for job in jobs]
            for done_count, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                rec = fut.result()
                records.append(rec)
                status = f"ERR({rec.error[:50]})" if rec.error else f"acc={rec.answer_accurate} tools={rec.tool_calls}"
                msg = (
                    f"[{done_count}/{len(jobs)}] {rec.model}@{rec.revision} {rec.query_id} r{rec.rep}: "
                    f"{rec.wall_seconds:.2f}s think_ch={rec.thinking_chars} out_tok={rec.output_tokens} {status}\n"
                )
                sys.stderr.write(msg)

    summary = build_summary_report(
        records,
        models,
        rev_labels,
        queries,
        sandbox_mode=args.sandbox,
        n_boot=args.bootstrap_samples,
        min_accuracy=args.min_accuracy,
        max_accuracy_drop=args.max_accuracy_drop,
    )
    markdown = render_markdown_report(summary)
    sys.stdout.write(markdown)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown, encoding="utf-8")

    return 0 if summary["gate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
