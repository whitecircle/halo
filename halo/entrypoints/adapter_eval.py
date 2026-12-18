"""PEFT adapter generation and the holdout scores recorded from it."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.data.calendar_holdout import ADAPTERS
from halo.entrypoints.run_store import RunStore
from halo.rewards.graders.choice_letter import grade_prediction


class AdapterRunner:
    """Load a HF model (hub id or local dir), optionally one PEFT LoRA; grade cases."""

    def __init__(
        self,
        *,
        model_name: str,
        adapter_path: Path | str | None = None,
        max_new_tokens: int = 8,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self.max_new_tokens = max_new_tokens
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        if self.adapter_path is not None:
            has_weights = (self.adapter_path / "adapter_model.safetensors").is_file() or (
                self.adapter_path / "adapter_model.bin"
            ).is_file()
            if not has_weights:
                raise FileNotFoundError(f"No adapter weights under {self.adapter_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map={"": 0} if device == "cuda" else None,
            trust_remote_code=True,
        )
        if device == "cpu":
            model = model.to(device)
        if self.adapter_path is not None:
            model = PeftModel.from_pretrained(model, str(self.adapter_path))
        self.model = model
        self.model.eval()

    def close(self) -> None:
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def generate(self, messages: list[dict[str, str]]) -> str:
        batch = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        with torch.inference_mode():
            tokens = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.decode(tokens[0, batch["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def predict_cases(self, cases: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for case in cases:
            raw = self.generate(case["messages"])
            yield grade_prediction(case, raw)


def gold_adapter(
    lora_scores: Mapping[str, float],
    *,
    adapters: Sequence[str] = ADAPTERS,
    tie_break: str = "C",
) -> str:
    best = max(float(lora_scores.get(a, 0.0)) for a in adapters)
    tied = [a for a in adapters if float(lora_scores.get(a, 0.0)) == best]
    if tie_break in tied:
        return tie_break
    return tied[0]


def build_holdout_row(
    case: dict[str, Any],
    graded_by_adapter: Mapping[str, dict[str, Any]],
    *,
    adapters: Sequence[str] = ADAPTERS,
) -> dict[str, Any]:
    missing = [a for a in adapters if a not in graded_by_adapter]
    if missing:
        raise KeyError(f"missing adapter grades for {case.get('id')}: {missing}")

    scores = {a: float(graded_by_adapter[a]["lora_score"]) for a in adapters}
    return {
        "id": case["id"],
        "user": case["user"],
        "slice": case["slice"],
        "expected_calendar": case["expected"],
        "feasible": case["feasible"],
        "context": {
            "user": case["user"],
            "slice": case["slice"],
            "request": case["messages"][0]["content"],
        },
        "lora_scores": scores,
        "gold_adapter": gold_adapter(scores, adapters=adapters),
        "adapter_answers": {a: graded_by_adapter[a]["answer"] for a in adapters},
        "adapter_preferred": {a: int(graded_by_adapter[a]["preferred"]) for a in adapters},
    }


def build_holdout(
    cases: Sequence[dict[str, Any]],
    predictions: Mapping[str, Sequence[dict[str, Any]]],
    *,
    adapters: Sequence[str] = ADAPTERS,
) -> list[dict[str, Any]]:
    by_adapter_id = {a: {row["id"]: row for row in predictions[a]} for a in adapters}
    for a in adapters:
        if a not in by_adapter_id:
            raise KeyError(f"missing predictions for adapter {a}")
    return [
        build_holdout_row(case, {a: by_adapter_id[a][case["id"]] for a in adapters}, adapters=adapters)
        for case in cases
    ]


def summarize_lora_prefs(
    predictions: Mapping[str, Sequence[dict[str, Any]]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, rows in predictions.items():
        n = len(rows) or 1
        out[name] = {
            "n": float(len(rows)),
            "preferred": sum(int(r["preferred"]) for r in rows) / n,
            "feasible": sum(int(r["feasible"]) for r in rows) / n,
            "mean_lora_score": sum(float(r["lora_score"]) for r in rows) / n,
        }
    return out


def record_adapter_predictions(
    store: RunStore,
    run_id: str,
    *,
    adapter: str,
    graded_rows: Sequence[dict[str, Any]],
) -> None:
    for row in graded_rows:
        store.add_result(
            run_id,
            case_id=row["id"],
            subject=adapter,
            kind="adapter_prediction",
            payload=dict(row),
            metrics={
                "lora_score": float(row["lora_score"]),
                "preferred": int(row["preferred"]),
                "feasible": int(row["feasible"]),
                "invalid": int(row.get("invalid", 0)),
            },
        )


def holdout_from_run(
    store: RunStore,
    run_id: str,
    cases: Sequence[dict[str, Any]],
    *,
    adapters: Sequence[str] = ADAPTERS,
) -> list[dict[str, Any]]:
    predictions = {a: store.result_payloads(run_id, subject=a, kind="adapter_prediction") for a in adapters}
    holdout = build_holdout(cases, predictions, adapters=adapters)
    for row in holdout:
        store.add_result(
            run_id,
            case_id=row["id"],
            subject="holdout",
            kind="holdout_case",
            payload=row,
            metrics={"lora_scores": row["lora_scores"], "gold_adapter": row["gold_adapter"]},
        )
    return holdout


def score_loras_into_store(
    store: RunStore,
    cases: Sequence[dict[str, Any]],
    *,
    adapters: Mapping[str, Any],
    model_name: str,
    runner_factory,
    meta: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Run each LoRA, write prediction results, freeze holdout rows on the same run."""
    run = store.start_run(
        "lora_score",
        meta={
            "model": model_name,
            "adapters": {k: str(v) for k, v in adapters.items()},
            **(meta or {}),
        },
    )
    try:
        for name, path in adapters.items():
            runner = runner_factory(path)
            try:
                graded = list(runner.predict_cases(list(cases)))
            finally:
                runner.close()
            record_adapter_predictions(store, run.id, adapter=name, graded_rows=graded)

        holdout = holdout_from_run(store, run.id, cases, adapters=tuple(adapters))
        summary = summarize_lora_prefs(
            {a: store.result_payloads(run.id, subject=a, kind="adapter_prediction") for a in adapters}
        )
        store.finish_run(run.id, meta_update={"summary": summary, "n_holdout": len(holdout)})
        return run.id, holdout
    except Exception as e:
        store.finish_run(run.id, status="failed", meta_update={"error": str(e)[:500]})
        raise
