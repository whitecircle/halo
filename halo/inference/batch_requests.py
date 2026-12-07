"""Many chat requests in parallel, resumable: completed rows land in a JSONL store named by the request
identity, so a re-run replays them instead of re-issuing them; a failed row is never written, so it retries. A torn
last line, in this store or any local JSONL output a run resumes from, is cut before the file is read."""

import asyncio
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm as async_tqdm

from halo.env import data_path
from halo.inference.openai_client import generate_openai_response
from halo.inference.response import OpenAIResponse

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ResumeLoad:
    results: list[OpenAIResponse | None]
    processed_indices: set[int]
    skipped_records: int = 0


def _sequence_digest(items: list) -> str:
    """Identity of a whole request sequence for the resume-store key. Callers pass the post-resume pending subset, and
    two subsets sharing a long system prompt agree on any prefix: a prefix key would replay one run's results onto the
    other's rows by index. Hashed element by element, so a large dataset is never serialized whole."""
    digest = hashlib.sha256()
    for item in items:
        digest.update(repr(item).encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _optional_int(value: object) -> int:
    return value if type(value) is int else 0


def _response_from_record(result: dict[str, object]) -> OpenAIResponse:
    answer = result.get("answer")
    # A null answer is legitimate with tool_calls; only neither-present is genuinely corrupt.
    if answer is None and not result.get("tool_calls"):
        raise ValueError("resume record is missing answer")

    finish_reason = result.get("finish_reason")
    reasoning = result.get("reasoning")
    return OpenAIResponse(
        answer=answer,
        reasoning=reasoning if isinstance(reasoning, str) else None,
        finish_reason=finish_reason if isinstance(finish_reason, str) else "",
        tool_calls=result.get("tool_calls"),
        prompt_tokens=_optional_int(result.get("prompt_tokens")),
        completion_tokens=_optional_int(result.get("completion_tokens")),
        total_tokens=_optional_int(result.get("total_tokens")),
    )


def _parse_resume_line(line: str) -> tuple[int, OpenAIResponse]:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise TypeError("resume record must be an object")

    index = data.get("index")
    if type(index) is not int:
        raise TypeError("resume record index must be an integer")

    result = data.get("result")
    if result is None:
        raise ValueError("empty resume record result")
    if not isinstance(result, dict):
        raise TypeError("resume record result must be an object")

    return index, _response_from_record(result)


def resume_store_path(
    *,
    model: str,
    messages: list[str] | list[list[dict]],
    temperature: float | None,
    max_tokens: int,
    tools: list[list[dict] | None] | None,
) -> str:
    """Under ``$HALO_DATA_ROOT``: a re-run must find it after the process and container that wrote it are gone."""
    hash_content = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "tools": None if tools is None else _sequence_digest(tools),
        "per_message_tools": tools is not None,
        "messages_sample": _sequence_digest(messages),
    }
    task_hash = hashlib.md5(json.dumps(hash_content, sort_keys=True).encode()).hexdigest()
    return data_path("inference", "resume", f"openai_requests_{task_hash}.jsonl")


def truncate_unfinished_line(path: Path) -> None:
    """Cut an unterminated last line, a write killed or out of space mid-line, from an append-only JSONL file. Left
    in place, the next append would extend it into one line no reader parses, and a cut inside a multi-byte character
    fails the UTF-8 decode of the whole file."""
    with path.open("rb") as file:
        complete = sum(len(line) for line in file if line.endswith(b"\n"))
        size = file.tell()
    if complete < size:
        logger.warning(
            "%s ends in a line an interrupted write left unfinished: cutting its %d bytes, so that row runs again",
            path,
            size - complete,
        )
        os.truncate(path, complete)


def load_resume_records(store_path: str, *, result_count: int) -> _ResumeLoad:
    results: list[OpenAIResponse | None] = [None] * result_count
    processed_indices: set[int] = set()
    skipped_records = 0
    path = Path(store_path)

    if not path.exists():
        return _ResumeLoad(results=results, processed_indices=processed_indices)

    truncate_unfinished_line(path)
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                index, response = _parse_resume_line(line)
            except (TypeError, ValueError):
                skipped_records += 1
                continue

            if index < 0 or index >= result_count:
                skipped_records += 1
                continue

            results[index] = response
            processed_indices.add(index)

    return _ResumeLoad(
        results=results,
        processed_indices=processed_indices,
        skipped_records=skipped_records,
    )


def append_resume_records(
    store_path: str,
    records: list[tuple[int, OpenAIResponse]],
) -> None:
    if not records:
        return

    path = Path(store_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for index, response in records:
            file.write(
                json.dumps(
                    {"index": index, "result": response.model_dump()},
                    ensure_ascii=False,
                )
                + "\n"
            )


async def parallel_openai_requests(
    model: str,
    messages: list[str] | list[list[dict]],
    *,
    client: AsyncOpenAI,
    flush_interval: int,
    temperature: float | None = 0.0,
    max_tokens: int = 512,
    max_workers: int = 8,
    resume: bool = True,
    tools: list[list[dict] | None] | None = None,
) -> list[OpenAIResponse | None]:
    """One request per entry, ``max_workers`` in flight. With ``resume``, results are appended to the store every
    ``flush_interval`` completions; a failed request is left ``None`` and unstored, so it retries on the next run.
    ``tools`` holds one list, or ``None``, per message."""
    if tools is not None and len(tools) != len(messages):
        raise ValueError(f"tools must hold one entry per message: got {len(tools)} for {len(messages)} messages.")

    results: list[OpenAIResponse | None] = [None] * len(messages)
    semaphore = asyncio.Semaphore(max_workers)

    async def process(index: int) -> tuple[int, OpenAIResponse | None]:
        try:
            async with semaphore:
                response = await generate_openai_response(
                    model,
                    messages[index],
                    client=client,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    tools=tools[index] if tools else None,
                )
                return index, response
        except Exception:
            # Non-fatal so one bad row cannot end the batch.
            logger.warning("Request %d failed; leaving it unprocessed for a re-run", index, exc_info=True)
            return index, None

    processed: set[int] = set()
    pending_records: list[tuple[int, OpenAIResponse]] = []
    store_path = None
    if resume:
        store_path = resume_store_path(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
        )
        logger.info("Checkpoint file path: %s", store_path)
        stored = load_resume_records(store_path, result_count=len(results))
        results = stored.results
        processed = stored.processed_indices
        if stored.skipped_records:
            logger.warning("Skipped %d invalid checkpoint records", stored.skipped_records)
        logger.info("Loaded %d results from %s", len(processed), store_path)

    def flush_resume_store() -> None:
        """A lost append means those rows re-run on resume: costly, not corrupting."""
        records, pending_records[:] = list(pending_records), []
        try:
            append_resume_records(store_path, records)
        except Exception:
            logger.error("Error saving incremental results", exc_info=True)

    todo = [index for index in range(len(messages)) if index not in processed]
    if not todo:
        logger.info("All requests have already been processed.")
        return results

    tasks = [asyncio.create_task(process(index)) for index in todo]
    progress_bar = async_tqdm(total=len(tasks), desc="Processing requests")
    completed = 0
    # process() never raises; a failure arrives as (index, None).
    for future in asyncio.as_completed(tasks):
        index, result = await future
        results[index] = result
        progress_bar.update(1)
        if not resume:
            continue
        completed += 1
        if result is not None:
            pending_records.append((index, result))
        if completed % flush_interval == 0:
            flush_resume_store()
    progress_bar.close()
    if resume:
        flush_resume_store()
    return results
