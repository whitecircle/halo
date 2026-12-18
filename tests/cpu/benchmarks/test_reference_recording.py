"""The reference kit's measurement logic: batch digests, token and sample counts for every method's batch keys,
throughput over distinct micro-batches, the steady window, the peak and first-step reductions, the process clock, the
canonical-row checks and the commit of an exported tree."""

import json
import subprocess
from types import SimpleNamespace

import pytest
import torch

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN as OFFLINE_REF_LOGPS
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.preference.dpo import DistributedDPOTrainer
from scripts.benchmarks.reference import recording


def _sft_batch(ids: list[list[int]], mask: list[list[int]] | None = None, labels=None, **extra) -> dict:
    batch = {"input_ids": torch.tensor(ids), **extra}
    if mask is not None:
        batch["attention_mask"] = torch.tensor(mask)
    if labels is not None:
        batch["labels"] = torch.tensor(labels)
    return batch


def _record(rank: int, dp_rank: int, dp_size: int, tokens: list[int], **fields) -> dict:
    record = {
        "rank": rank,
        "data_parallel_rank": dp_rank,
        "data_parallel_size": dp_size,
        "step_tokens": tokens,
        "step_samples": [1] * len(tokens),
        "batch_digests": [f"dp{dp_rank}-{step}" for step in range(len(tokens))],
        "layout_digests": [f"layout{step}" for step in range(len(tokens))],
        "row_digests": [],
        "label_digests": [],
        "peak_allocated_gib": 10.0,
        "peak_reserved_gib": 12.0,
        "first_step_end": 160.0,
        "window_start": 200.0,
        "process_start": 100.0,
        "stepped_parameters": [4] * len(tokens),
        "parameter_steps": [1] * len(tokens),
    }
    return record | fields


STEP_TIMES = [10.0, 10.0, 10.0, 10.0, 10.0, 1.0, 1.0]
TRAINER = SimpleNamespace(parallelism_config=SimpleNamespace(get_data_parallel_rank=lambda: 0, data_parallel_size=1))


def test_importing_recording_patches_nothing():
    assert DistributedTrainerMixin.training_step.__qualname__ == "DistributedTrainerMixin.training_step"
    assert recording.script_runner.configure_balancing_and_build_callbacks.__module__ == "halo.entrypoints.script"


def test_the_digest_covers_what_is_trained_and_leaves_kernel_inputs_to_the_layout_digest():
    batch = _sft_batch([[1, 2, 3, 4]], [[1, 1, 1, 1]], [[-100, 2, 3, 4]], position_ids=torch.tensor([[0, 1, 2, 3]]))
    batch["advantages"] = torch.tensor([0.5])
    reference, layout = recording.batch_digest(batch), recording.layout_digest(batch)
    for key, changed in (
        ("input_ids", torch.tensor([[1, 2, 3, 5]])),
        ("attention_mask", torch.tensor([[1, 1, 1, 0]])),
        ("labels", torch.tensor([[-100, -100, 3, 4]])),
        ("advantages", torch.tensor([0.5000001])),
        ("advantages", torch.tensor([0.5], dtype=torch.float64)),
    ):
        assert recording.batch_digest(batch | {key: changed}) != reference, key
    for key, changed in (
        ("position_ids", torch.tensor([[0, 1, 0, 1]])),
        ("cu_seq_lens_q", torch.tensor([0, 4])),
    ):
        assert recording.batch_digest(batch | {key: changed}) == reference, (
            f"{key} is a kernel input, not trained data"
        )
        assert recording.layout_digest(batch | {key: changed}) != layout, key
    assert len(reference) == recording.DIGEST_HEX_CHARS


def test_the_digest_ignores_padding_and_keeps_the_row_boundaries():
    two_rows = _sft_batch([[1, 2, 0], [3, 4, 5]], [[1, 1, 0], [1, 1, 1]], [[1, 2, -100], [3, 4, 5]])
    wider = _sft_batch([[1, 2, 0, 0], [3, 4, 5, 0]], [[1, 1, 0, 0], [1, 1, 1, 0]], [[1, 2, 9, 9], [3, 4, 5, 9]])
    assert recording.batch_digest(wider) == recording.batch_digest(two_rows), "more padding is not other data"
    moved = _sft_batch([[1, 2, 3], [4, 5, 0]], [[1, 1, 1], [1, 1, 0]], [[1, 2, 3], [4, 5, -100]])
    assert recording.batch_digest(moved) != recording.batch_digest(two_rows), "a token moved to the other row"


def test_the_digest_ignores_key_order_index_dtype_and_the_runs_own_reference_logps():
    batch = _sft_batch([[1, 2, 3]], [[1, 1, 1]], [[-100, 2, 3]])
    reference = recording.batch_digest(batch)
    reordered = dict(reversed(list(batch.items())))
    assert recording.batch_digest(reordered) == reference
    assert recording.batch_digest(batch | {"input_ids": batch["input_ids"].to(torch.int32)}) == reference
    computed = DistributedDPOTrainer.REFERENCE_COLUMNS
    swept = recording.batch_digest(batch | {"ref_chosen_logps": torch.tensor([-1.25])}, computed)
    assert recording.batch_digest(batch | {"ref_chosen_logps": torch.tensor([-1.5])}, computed) == swept
    assert swept != reference, "a run that sweeps the reference before training moves a forward out of the step"
    assert recording.batch_digest(batch | {"ref_chosen_logps": torch.tensor([-1.25])}) != swept


def _offline_grpo_batch(group_size: int = 4, ref_logps: list[float] | None = None, **row) -> dict:
    row = {"prompt_input_ids": [5, 6], "completion_input_ids": [7, 8, 9], "advantage": 0.5, "group_id": 0} | row
    row |= {"group_size": group_size} | ({OFFLINE_REF_LOGPS: ref_logps} if ref_logps is not None else {})
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)([row])


def _recorded_digest(batch: dict, trainer=TRAINER) -> str:
    recorder = recording.BatchRecorder()
    recorder.record(trainer, batch)
    recorder.close_step()
    return recorder.batch_digests[0]


def test_offline_grpo_reference_logps_are_the_trainers_own_and_its_group_size_is_trained():
    batch = _offline_grpo_batch(ref_logps=[-0.3, -0.4, -0.5])
    assert OFFLINE_REF_LOGPS in batch
    reference = _recorded_digest(batch)
    assert _recorded_digest(_offline_grpo_batch(ref_logps=[-3.0, -4.0, -5.0])) == reference, (
        "the run-start sweep fills the reference log-probs, so a faster reference forward is not a data change"
    )
    assert reference != _recorded_digest(_offline_grpo_batch()), "a batch whose reference the step computes differs"
    assert recording.batch_digest(_offline_grpo_batch(group_size=2)) != recording.batch_digest(_offline_grpo_batch())
    assert recording.layout_digest(_offline_grpo_batch(group_size=2)) == recording.layout_digest(_offline_grpo_batch())


def test_each_token_key_is_read_at_its_own_mask_when_widths_coincide():
    # Prompt and completion pad to one width, so a lookup by shape would read one under the other's mask.
    batch = _offline_grpo_batch(prompt_input_ids=[5, 6, 4])
    cut = batch | {"completion_attention_mask": torch.tensor([[1, 1, 0]])}
    assert recording.batch_digest(cut) != recording.batch_digest(batch), "a cut completion trains other tokens"
    padded = batch | {
        "prompt_input_ids": torch.tensor([[0, 5, 6, 4]]),
        "prompt_attention_mask": torch.tensor([[0, 1, 1, 1]]),
        "completion_input_ids": torch.tensor([[7, 8, 9, 0]]),
        "completion_attention_mask": torch.tensor([[1, 1, 1, 0]]),
    }
    assert recording.batch_digest(padded) == recording.batch_digest(batch), "padding both sides wider is layout"
    student = _sft_batch([[1, 2, 3, 0]], [[1, 1, 1, 0]], [[-100, 2, 3, -100]])
    teacher = {
        "teacher_input_ids": torch.tensor([[9, 1, 2, 3]]),
        "teacher_attention_mask": torch.tensor([[1, 1, 1, 1]]),
    }
    distill = student | teacher | {"teacher_labels": torch.tensor([[-100, -100, 2, 3]])}
    moved = distill | {"teacher_labels": torch.tensor([[-100, -100, 2, 4]])}
    assert recording.batch_digest(moved) != recording.batch_digest(distill), "teacher labels read at their own mask"


def test_the_trained_integer_keys_beside_the_ids_are_content():
    batch = _sft_batch([[1, 2, 3]], [[1, 1, 1]], label=torch.tensor([True]), completion_mask=torch.tensor([[0, 1, 1]]))
    reference, layout = recording.batch_digest(batch), recording.layout_digest(batch)
    for key, changed in (("label", torch.tensor([False])), ("completion_mask", torch.tensor([[0, 0, 1]]))):
        assert recording.batch_digest(batch | {key: changed}) != reference, key
        assert recording.layout_digest(batch | {key: changed}) == layout, key
    # A classification batch: one class index per row beside [rows, length] ids, read whole.
    classified = _sft_batch([[1, 2, 0], [3, 4, 5]], [[1, 1, 0], [1, 1, 1]], [1, 0])
    assert recording.batch_digest(classified | {"labels": torch.tensor([0, 0])}) != recording.batch_digest(classified)


def test_the_callback_records_each_named_signal_and_refuses_one_never_logged():
    callback = recording.RecordingCallback(recording.BatchRecorder(), "s.py", "c.yaml", 0.0, ["logps/chosen"])
    for step in range(3):
        callback.on_log(None, None, None, logs={"loss": 0.69, "logps/chosen": -2100.0 - step, "other": 1.0})
    callback.on_log(None, None, None, logs={"train_runtime": 9.0})
    assert recording.require_logged_signals(callback.signals) == {"logps/chosen": [-2100.0, -2101.0, -2102.0]}
    with pytest.raises(RuntimeError, match=r"never logged \['logps/rejected'\]"):
        recording.require_logged_signals({"logps/chosen": [-1.0], "logps/rejected": []})


def test_a_classification_row_matches_its_canonical_class_index(tmp_path):
    canonical = tmp_path / "canonical.jsonl"
    canonical.write_text(
        '{"row": 0, "input_ids": [1, 2], "labels": 1}\n{"row": 1, "input_ids": [3, 4, 5], "labels": 0}\n'
    )
    keys = recording.read_canonical_keys(canonical)
    index = recording.load_canonical_index(canonical, keys)
    classified = _sft_batch([[1, 2, 0], [3, 4, 5]], [[1, 1, 0], [1, 1, 1]], [1, 0])
    for labels, result in (([1, 0], "exact match"), ([0, 0], "MISMATCH")):
        batch = classified | {"labels": torch.tensor(labels)}
        record = {"rank": 0, "row_digests": [recording.row_digests(batch, keys)]}
        record["label_digests"] = [recording.label_digests(batch, 2)]
        assert recording.resolve_canonical_checks([record], index)["data_verification"]["result"] == result


@pytest.mark.parametrize(
    ("batch", "tokens", "samples"),
    [
        (_sft_batch([[1, 2, 3, 0], [4, 5, 0, 0]], [[1, 1, 1, 0], [1, 1, 0, 0]]), 5, 2),
        (_sft_batch([[1, 2, 3, 4, 5, 6]]), 6, 1),
        (
            {
                "prompt_input_ids": torch.tensor([[0, 7, 8], [7, 8, 9]]),
                "prompt_attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]]),
                "chosen_input_ids": torch.tensor([[1, 2], [3, 0]]),
                "chosen_attention_mask": torch.tensor([[1, 1], [1, 0]]),
                "rejected_input_ids": torch.tensor([[4, 0], [5, 6]]),
                "rejected_attention_mask": torch.tensor([[1, 0], [1, 1]]),
            },
            11,
            2,
        ),
        (
            {
                "prompt_input_ids": torch.tensor([[7, 8]]),
                "prompt_attention_mask": torch.tensor([[1, 1]]),
                "completion_input_ids": torch.tensor([[1, 2, 3]]),
                "completion_attention_mask": torch.tensor([[1, 1, 0]]),
                "advantage": torch.tensor([0.5]),
                "group_id": torch.tensor([3]),
            },
            4,
            1,
        ),
        (
            {
                "prompt_ids": torch.tensor([[7, 8, 9]]),
                "prompt_mask": torch.tensor([[0, 1, 1]]),
                "completion_ids": torch.tensor([[1, 2]]),
                "completion_mask": torch.tensor([[1, 1]]),
            },
            4,
            1,
        ),
    ],
    ids=["sft-padded", "sft-unmasked", "smpo", "offline-grpo", "prompt-completion"],
)
def test_tokens_and_samples_are_counted_for_every_methods_keys(batch, tokens, samples):
    assert recording.count_batch(batch) == (tokens, samples)


def test_a_batch_without_token_ids_raises():
    with pytest.raises(ValueError, match="no token ids"):
        recording.count_batch({"pixel_values": torch.zeros(1, 3), "position_ids": torch.tensor([[0, 1]])})
    recorder = recording.BatchRecorder()
    with pytest.raises(TypeError, match="online and environmental GRPO"):
        recorder.record(SimpleNamespace(), [{"prompt": "hi"}])
    # At the micro-batch's arrival, not at the step's end.
    with pytest.raises(ValueError, match="no token ids"):
        recorder.record(SimpleNamespace(), {"pixel_values": torch.zeros(1, 3)})
    assert recorder.pending == []


def _summary(records: list[dict]) -> dict:
    return recording.summarize(records, STEP_TIMES, [7.0] * len(STEP_TIMES), [1.0] * len(STEP_TIMES))


def test_shared_batches_count_once_per_data_parallel_rank():
    tokens = [4096] * len(STEP_TIMES)
    ep8 = _summary([_record(rank, rank, 8, tokens) for rank in range(8)])
    cp2 = _summary([_record(rank, rank // 2, 4, tokens) for rank in range(8)])
    assert ep8["tokens_per_step_list"] == [8 * 4096] * len(STEP_TIMES)
    assert cp2["tokens_per_step_list"] == [4 * 4096] * len(STEP_TIMES)
    # The window is steps 6 and 7: 2 seconds.
    assert ep8["tokens_per_second_per_gpu"] == pytest.approx(8 * 4096 * 2 / 2 / 8)
    assert cp2["tokens_per_second_per_gpu"] == pytest.approx(4 * 4096 * 2 / 2 / 8)
    assert cp2["cluster_tokens_per_second"] == pytest.approx(4 * 4096)
    assert (cp2["world_size"], cp2["data_parallel_size"]) == (8, 4)


def test_partners_that_trained_different_batches_raise():
    records = [_record(rank, rank // 2, 4, [4096] * len(STEP_TIMES)) for rank in range(8)]
    records[3]["batch_digests"] = ["other"] * len(STEP_TIMES)
    with pytest.raises(ValueError, match=r"ranks \[2, 3\] share data-parallel rank 1"):
        _summary(records)
    with pytest.raises(ValueError, match="ran no training_step"):
        _summary([_record(0, None, None, [])])
    uneven = [_record(rank, 0 if rank < 3 else 1, 2, [4096] * len(STEP_TIMES)) for rank in range(4)]
    with pytest.raises(ValueError, match=r"hold \[1, 3\] ranks each"):
        _summary(uneven)


def test_the_steady_window_starts_at_the_measured_step():
    wall, count, cluster, per_gpu = recording.steady_window([5.0, 5.0, 2.0, 2.0], [10, 10, 30, 50], 2, 3)
    assert (wall, count, cluster, per_gpu) == (4.0, 80, 20.0, 10.0)
    assert recording.steady_window([5.0, 5.0], [10, 10], 2, 3)[2:] == (None, None)
    with pytest.raises(ValueError, match="trained no token"):
        recording.steady_window([5.0, 5.0, 2.0], [10, 10, 0], 2, 3)


def test_peaks_and_time_to_first_step_take_the_worst_rank():
    tokens = [10] * len(STEP_TIMES)
    records = [
        _record(0, 0, 2, tokens, peak_allocated_gib=30.0, peak_reserved_gib=31.0, first_step_end=150.0),
        _record(1, 1, 2, tokens, peak_allocated_gib=20.0, peak_reserved_gib=40.0, process_start=90.0),
    ]
    summary = _summary(records)
    assert (summary["peak_mem_allocated_gib"], summary["peak_mem_reserved_gib"]) == (30.0, 40.0)
    assert summary["time_to_first_step_s"] == 70.0


def test_the_time_to_the_measured_window_takes_the_worst_rank_and_the_optimizer_steps_are_kept_per_rank():
    tokens = [10] * len(STEP_TIMES)
    records = [
        _record(0, 0, 2, tokens, window_start=230.0),
        _record(1, 1, 2, tokens, process_start=90.0, stepped_parameters=[4, 4, 4, 0, 4, 4, 4]),
    ]
    summary = _summary(records)
    assert summary["time_to_window_s"] == 130.0
    assert summary["stepped_parameters"] == {"0": [4] * len(STEP_TIMES), "1": [4, 4, 4, 0, 4, 4, 4]}
    assert summary["parameter_steps"] == {"0": [1] * len(STEP_TIMES), "1": [1] * len(STEP_TIMES)}
    assert _summary([_record(0, 0, 1, tokens, window_start=None)])["time_to_window_s"] is None


def test_the_recorder_counts_the_parameters_each_training_steps_optimizer_steps_ran_over_with_a_gradient():
    recorder = recording.BatchRecorder()
    handle = recording.install_optimizer_step_hook(recorder)
    try:
        weight, bias = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.zeros(1))
        adamw, sgd = torch.optim.AdamW([weight]), torch.optim.SGD([bias], lr=0.1)
        (weight.sum() + bias.sum()).backward()
        adamw.step()  # one optimizer per parameter: a split layout
        sgd.step()
        recorder.close_step()
        recorder.close_step()  # no optimizer step
        adamw.step()
        adamw.step()  # the same parameter stepped twice
        recorder.close_step()
        adamw.zero_grad()
        sgd.zero_grad()
        adamw.step()  # a step over parameters that hold no gradient: no backward ran
        sgd.step()
        recorder.close_step()
    finally:
        handle.remove()
    weight.grad = torch.ones(2)
    adamw.step()
    recorder.close_step()
    assert recorder.stepped_parameters == [2, 0, 1, 0, 0]
    assert recorder.parameter_steps == [1, 0, 2, 0, 0]


def test_the_callback_marks_the_end_of_the_step_before_the_measured_window(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    callback = recording.RecordingCallback(recording.BatchRecorder(), "s.py", "c.yaml", 0.0)
    callback.on_train_begin(None, None, None)
    for step in range(1, recording.MEASURED_FROM_STEP + 1):
        before = recording.time.time()
        callback.on_step_end(None, None, None)
        if step < recording.MEASURED_FROM_STEP - 1:
            assert callback.window_start is None, step
        elif step == recording.MEASURED_FROM_STEP - 1:
            assert before <= callback.window_start <= recording.time.time()
            start = callback.window_start
    assert callback.window_start == start and callback.first_step_end is not None
    assert callback.recorder.stepped_parameters == [0] * recording.MEASURED_FROM_STEP


def test_process_start_reads_the_boot_clock_not_uptime():
    # A command name holding spaces and a parenthesis; field 22 (starttime) is 12345 ticks.
    fields = ["S", *[str(n) for n in range(4, 22)], "12345", "0"]
    stat = f"4242 (python (x) y) {' '.join(fields)}"
    assert recording.process_start_time(stat, boot_clock_s=223.45, ticks_per_s=100, now=1000.0) == pytest.approx(900.0)


def _write_canonical(tmp_path, rows: list[dict]):
    path = tmp_path / "canonical.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_canonical_rows_are_found_and_their_labels_checked(tmp_path):
    canonical = [
        {"row": 0, "input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"row": 1, "input_ids": [4, 5, 6], "labels": [-100, 5, 6]},
    ]
    path = _write_canonical(tmp_path, canonical)
    keys = recording.read_canonical_keys(path)
    assert keys == ("input_ids",)
    index = recording.load_canonical_index(path, keys)
    batch = _sft_batch([[4, 5, 6, 0], [1, 2, 3, 0], [9, 9, 9, 0]], [[1, 1, 1, 0]] * 3, [[-100, 5, 6, -100]] * 3)
    recorder = recording.BatchRecorder(canonical_keys=keys)
    recorder.record(TRAINER, batch)
    recorder.close_step()
    record = {"rank": 0, "row_digests": recorder.row_digests, "label_digests": recorder.label_digests}
    checks = recording.resolve_canonical_checks([record], index)
    assert checks["order_verification"]["canonical_rows_by_rank"] == {"0": [1, 0, -1]}
    verification = checks["data_verification"]
    found = (verification["rows_checked"], verification["rows_missing"], verification["label_mismatches"])
    assert found == (2, 1, 1)
    assert verification["first_label_mismatches"] == [{"rank": 0, "micro_batch": 0, "position": 1, "row": 0}]
    assert verification["result"] == "MISMATCH"
    assert (recorder.step_tokens, recorder.step_samples) == ([9], [3])


def test_a_batch_without_labels_is_a_label_mismatch(tmp_path):
    path = _write_canonical(tmp_path, [{"row": 0, "input_ids": [1, 2], "labels": [-100, 2]}])
    index = recording.load_canonical_index(path, ("input_ids",))
    batch = _sft_batch([[1, 2]])
    record = {
        "rank": 0,
        "row_digests": [recording.row_digests(batch, ("input_ids",))],
        "label_digests": [recording.label_digests(batch, 1)],
    }
    assert recording.resolve_canonical_checks([record], index)["data_verification"]["label_mismatches"] == 1
    with_labels = record | {
        "label_digests": [recording.label_digests(batch | {"labels": torch.tensor([[-100, 2]])}, 1)]
    }
    assert recording.resolve_canonical_checks([with_labels], index)["data_verification"]["result"] == "exact match"


def test_preference_canonical_rows_match_on_their_own_keys(tmp_path):
    canonical = {"row": 7, "prompt_input_ids": [7, 8], "chosen_input_ids": [1], "rejected_input_ids": [2, 3]}
    path = _write_canonical(tmp_path, [canonical])
    keys = recording.read_canonical_keys(path)
    batch = {
        "prompt_input_ids": torch.tensor([[0, 7, 8]]),
        "prompt_attention_mask": torch.tensor([[0, 1, 1]]),
        "chosen_input_ids": torch.tensor([[1, 0]]),
        "chosen_attention_mask": torch.tensor([[1, 0]]),
        "rejected_input_ids": torch.tensor([[2, 3]]),
        "rejected_attention_mask": torch.tensor([[1, 1]]),
    }
    assert recording.row_digests(batch, keys) == [recording.canonical_row_digest(canonical, keys)]
    with pytest.raises(ValueError, match="hold no key"):
        recording.read_canonical_keys(_write_canonical(tmp_path, [{"row": 0, "text": "plain"}]))


def test_an_exported_tree_inside_a_checkout_has_no_commit(tmp_path):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q", str(tmp_path)], check=True)
    subprocess.run([*git, "-C", str(tmp_path), "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    exported = tmp_path / "trees" / "base"
    exported.mkdir(parents=True)
    assert recording.find_tree_commit(exported) is None
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True)
    assert recording.find_tree_commit(tmp_path) == head.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
