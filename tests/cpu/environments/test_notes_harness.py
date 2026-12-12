#!/usr/bin/env python
"""The code-contests notes harness: a section's header may name its own mode, the notes calls stay in the conversation
as the model's one copy of its notes, each turn's prompt extends the last one's, a turn of text alone goes on, and the
judge and the system prompt read the notes as the working."""

import json

import pytest

from halo.environments.episodes.episode_keys import COMPLETED_KEY, LAST_TURN_KEY
from halo.environments.sandbox.local import LocalSubprocessSandbox
from halo.environments.tasks.coding.code_contests import NOTES_KEY, CodeContestsEnvironment
from halo.environments.tasks.coding.code_contests_prompts import (
    AUDIT_CHECKS,
    LATER_RUN_REFUSAL_NOTE,
    NOTES_CHECK_DESCRIPTIONS,
    NOTES_CHECKS,
)
from halo.environments.tools.definitions import ToolCallRefused
from halo.environments.tools.notes import NOTES_TOOL, notes_after_call

_ECHO = "print(int(input()) + 1)"


def _env(notes=False, **kwargs):
    return CodeContestsEnvironment(
        language="python", sandbox=LocalSubprocessSandbox(), max_test_calls=6, notes=notes, **kwargs
    )


def _reset(env):
    answer = {"tests": [{"input": "1\n", "output": "2\n"}]}
    ids, steps = env.reset(["Add one to n."], [{"answer": json.dumps(answer)}])
    return ids, steps[0]


def _turn(env, ids, text, *calls):
    base = len(env.get_trajectories(ids)[0].messages)
    tool_calls = [
        {"id": f"t{base}c{i}", "function": {"name": name, "arguments": json.dumps(arguments)}}
        for i, (name, arguments) in enumerate(calls)
    ]
    return env.step(ids, [text], [{"finish_reason": "stop", "tool_calls": tool_calls}])[0]


def test_one_call_writes_several_sections_and_leaves_the_others():
    notes = notes_after_call({}, "## idea\ngreedy by deadline\n## tests\nnone yet", None)
    notes = notes_after_call(notes, "## tests\nsample ok", "replace")
    notes = notes_after_call(notes, "## idea\nexchange argument holds", "append")
    assert notes == {"idea": "greedy by deadline\nexchange argument holds", "tests": "sample ok"}
    assert notes_after_call(notes, "## tests\n", None) == {"idea": notes["idea"]}
    assert notes_after_call({}, "plain text without headers", None) == {"main": "plain text without headers"}


def test_an_append_of_what_a_section_already_ends_with_adds_no_copy():
    """A call that resends unchanged sections in append mode would stack copies of them; text new to the section's end
    still appends, a repeat of an earlier line included."""
    notes = {"problem": "n <= 1e5", "tests": "sample ok"}
    resent = notes_after_call(notes, "## problem\nn <= 1e5\n## tests\nlarge ok", "append")
    assert resent == {"problem": "n <= 1e5", "tests": "sample ok\nlarge ok"}
    assert notes_after_call(resent, "## tests (append)\nlarge ok  \n", None) == resent
    assert notes_after_call(resent, "## tests (append)\nsample ok", None)["tests"] == "sample ok\nlarge ok\nsample ok"
    # Only whole lines: text a line merely ends with is new.
    assert notes_after_call({"tests": "run 2: n=10 ok"}, "## tests (append)\n0 ok", None) == {
        "tests": "run 2: n=10 ok\n0 ok"
    }


def test_an_append_compares_whole_lines_indentation_kept_and_adds_no_blank_body():
    """A resent indented line adds no copy; a line equal to the section's last one only once its indentation is
    stripped is new text; a body of whitespace alone adds nothing."""
    indented = {"tests": "case 3:\n    edge ok"}
    assert notes_after_call(indented, "## tests (append)\n    edge ok", None) == indented
    assert notes_after_call({"tests": "x"}, "## tests (append)\n   x", None) == {"tests": "x\n   x"}
    assert notes_after_call({"tests": "x"}, "## tests (append)\n   \n", None) == {"tests": "x"}


def test_a_header_writing_its_mode_in_another_form_is_refused():
    """Read as a name, such a header would start a section the model believes it appended to or replaced."""
    for header in ("## tests(append)", "## tests (Append)", "## next(replace)"):
        with pytest.raises(ToolCallRefused) as refused:
            notes_after_call({"tests": "sample ok"}, f"{header}\nlarge ok", None)
        assert f"'{header}'" in str(refused.value) and "'## <name> (append)' or '## <name> (replace)'" in str(
            refused.value
        )


def test_a_long_section_name_is_a_header_not_body_text():
    name = "observations about the constraints and the bound on k"
    assert notes_after_call({}, f"## {name}\nk <= n", None) == {name: "k <= n"}


def test_a_header_naming_a_mode_gives_that_section_alone_its_mode():
    """One call appends to one section and replaces another, which a mode per call cannot; the name is kept bare."""
    notes = {"tests": "sample ok", "next": "run a large case"}
    appended = {"tests": "sample ok\nlarge case ok", "next": "submit"}
    assert notes_after_call(notes, "## tests (append)\nlarge case ok\n## next\nsubmit", None) == appended
    assert notes_after_call(notes, "## next (replace)\nsubmit\n## tests\nlarge case ok", "append") == appended
    assert notes_after_call(notes, "## next (replace)\n", "append") == {"tests": "sample ok"}


def test_a_header_naming_no_mode_keeps_its_whole_name_and_takes_the_calls_mode():
    notes = notes_after_call({"next": "run"}, "## idea (draft)\ngreedy\n## next  \nsubmit", "append")
    assert notes == {"next": "run\nsubmit", "idea (draft)": "greedy"}


def test_a_turn_can_analyse_note_and_act_and_its_notes_call_stays_in_the_conversation():
    """No turn of the environment's own shows the notes: the model reads them from its calls, kept as written."""
    env = _env(notes=True)
    ids, first = _reset(env)
    assert [m["role"] for m in first.observation] == ["system", "user"]
    step = _turn(
        env,
        ids,
        "Testing the formula.",
        ("notes", {"text": "## idea\nanswer = n + 1\n## next\nrun the sample"}),
        ("python_repl", {"code": _ECHO, "stdin": "1\n"}),
    )
    assert [m["role"] for m in step.observation] == ["system", "user", "assistant", "tool", "tool"]
    assert step.observation[-2]["content"] == "Notes saved; sections: idea, next."
    assert step.observation[-1]["content"].startswith("2")
    shown = json.loads(step.observation[-3]["tool_calls"][0]["function"]["arguments"])["text"]
    assert shown == "## idea\nanswer = n + 1\n## next\nrun the sample"
    assert step.trajectory.info[NOTES_KEY] == {"idea": "answer = n + 1", "next": "run the sample"}


def test_each_turns_prompt_extends_the_last_ones_by_its_turn_and_replies():
    """The prompt is the conversation itself, so nothing rewrites an earlier turn: every turn's prompt is the one before
    it plus that turn's message and replies, whatever the calls did."""
    env = _env(notes=True)
    ids, step = _reset(env)
    sent = [step.observation]
    plan = [
        ("look at n", [("notes", {"text": "## idea\nn + 1"})]),
        ("think more", []),
        ("try it", [("python_repl", {"code": _ECHO, "stdin": "1\n"}), ("notes", {"text": "## tests (append)\nok"})]),
        ("record", [("notes", {"text": "## idea\n"}), ("notes", {"text": 7})]),
    ]
    for text, calls in plan:
        step = _turn(env, ids, text, *calls) if calls else env.step(ids, [text], [{"finish_reason": "stop"}])[0]
        sent.append(step.observation)
    for before, after in zip(sent, sent[1:], strict=False):
        assert after[: len(before)] == before and after[len(before)]["role"] == "assistant"
    assert not env.rewrites_history_in_view
    assert step.trajectory.info[NOTES_KEY] == {"tests": "ok", "main": "7"}


def test_a_turn_of_text_alone_goes_on_with_a_nudge():
    env = _env(notes=True)
    ids, _ = _reset(env)
    step = env.step(ids, ["Let me think about the constraints first."], [{"finish_reason": "stop"}])[0]
    assert not step.done
    assert step.observation[-1] == {"role": "user", "content": CodeContestsEnvironment.TEXT_TURN_NUDGE}
    assert env.rollout_metrics(step.trajectory)["episode/text_turns"] == 1.0


@pytest.mark.parametrize("ending", ["last_turn", "max_turns"])
def test_a_text_turn_that_ends_the_episode_ends_it_truncated_and_unnudged(ending):
    env = _env(notes=True, max_turns=2)
    ids, _ = _reset(env)
    if ending == "max_turns":
        assert not env.step(ids, ["First thoughts."], [{"finish_reason": "stop"}])[0].done
    context = {"finish_reason": "stop", LAST_TURN_KEY: ending == "last_turn"}
    step = env.step(ids, ["More thoughts."], [context])[0]
    assert step.done and step.truncated and not step.trajectory.info.get(COMPLETED_KEY)
    assert step.observation[-1]["role"] == "assistant"


@pytest.mark.parametrize(
    ("action", "finish_reason", "nudge", "counter"),
    [
        ("Let me bound k by", "length", CodeContestsEnvironment.LENGTH_CUTOFF_NUDGE, "episode/length_cutoff_turns"),
        ("", "stop", CodeContestsEnvironment.EMPTY_TURN_NUDGE_NO_REASONING, "episode/empty_turns"),
    ],
    ids=["cut", "empty"],
)
def test_under_notes_a_cut_or_empty_turn_recovers_as_one_never_as_a_text_turn(action, finish_reason, nudge, counter):
    env = _env(notes=True)
    ids, _ = _reset(env)
    step = env.step(ids, [action], [{"finish_reason": finish_reason}])[0]
    assert not step.done and step.trajectory.messages[-1].content == nudge
    # The empty turn shows nothing, so the request leaves it out and its nudge joins the task turn.
    shown = step.observation[-1]["content"]
    assert shown == nudge if action else shown.endswith(f"\n\n{nudge}")
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics[counter] == 1.0 and metrics["episode/text_turns"] == 0.0


def test_without_notes_a_text_turn_is_the_final_answer():
    env = _env()
    ids, _ = _reset(env)
    assert env.step(ids, ["The answer is n + 1."], [{"finish_reason": "stop"}])[0].done


@pytest.mark.parametrize("arguments", [{"text": "## idea\nx", "mode": "write"}, {"text": ""}], ids=["mode", "empty"])
def test_a_refused_notes_call_changes_nothing(arguments):
    env = _env(notes=True)
    ids, _ = _reset(env)
    _turn(env, ids, "", ("notes", {"text": "## idea\nshort"}))
    step = _turn(env, ids, "", ("notes", arguments))
    assert step.observation[-1]["content"].startswith("Error:")
    assert step.trajectory.info[NOTES_KEY] == {"idea": "short"}
    assert json.loads(step.observation[-2]["tool_calls"][0]["function"]["arguments"]) == arguments


def test_only_empty_text_is_refused_as_holding_no_section():
    env = _env(notes=True)
    ids, _ = _reset(env)
    step = _turn(env, ids, "", ("notes", {"text": " \n"}), ("notes", {"text": "no header yet"}))
    empty, headless = (m["content"] for m in step.observation if m["role"] == "tool")
    assert empty.startswith("Error: notes: the text is empty;")
    assert headless == "Notes saved; sections: main."


def test_the_notes_metrics_count_every_admitted_notes_call_and_the_notes_size():
    env = _env(notes=True)
    ids, _ = _reset(env)
    _turn(env, ids, "", ("notes", {"text": "## idea\nn + 1"}), ("notes", {"text": "## tests\nok"}))
    step = _turn(env, ids, "", ("notes", {"text": ""}), ("notes", {"text": "## a\nb", "mode": "write"}))
    metrics = env.rollout_metrics(step.trajectory)
    # The empty call ran and was refused; the unknown mode was refused before it ran.
    assert metrics["episode/notes_calls"] == 3.0
    assert metrics["episode/notes_chars"] == len("idea" + "n + 1" + "tests" + "ok")


def test_a_stored_call_with_no_function_is_an_unknown_tool_and_the_notes_stay():
    env = _env(notes=True)
    ids, _ = _reset(env)
    _turn(env, ids, "", ("notes", {"text": "## idea\nn + 1"}))
    step = env.step(ids, [""], [{"finish_reason": "stop", "tool_calls": [{"id": "x", "function": None}]}])[0]
    assert step.observation[-1]["content"].startswith("Error: Unknown tool")
    assert step.trajectory.info[NOTES_KEY] == {"idea": "n + 1"}


def test_notes_is_a_switch():
    with pytest.raises(ValueError, match="notes"):
        _env(notes={})


def test_without_thinking_code_contests_needs_the_notes_harness():
    """Without notes the reply rule allows a summary only and the audit vetoes working-out in the reply, so a policy
    with no reasoning step would have nowhere to work."""
    _env(notes=True).reject_settings_without_thinking()
    with pytest.raises(ValueError, match="needs the notes harness"):
        _env().reject_settings_without_thinking()


def test_under_notes_the_judge_reads_the_notes_as_the_working_and_audits_the_records():
    plain, notes = ({c.name: c for c in env.JUDGE_CHECKS} for env in (_env(), _env(notes=True)))
    assert set(notes) - set(plain) == {c.name for c in NOTES_CHECKS}
    assert {name for name in plain if notes[name] != plain[name]} == set(NOTES_CHECK_DESCRIPTIONS)
    assert all("{" not in c.description for c in notes.values())
    # unexplained_program adds two units, priced as verdict_probe is, so a notes recipe's judge weight is 9 units;
    # false_record is logged, and neither gates credit.
    assert sum(c.share for c in notes.values()) == sum(c.share for c in plain.values()) + 2
    assert notes["unexplained_program"].share == plain["verdict_probe"].share and notes["false_record"].share == 0
    assert not any(c.veto for c in NOTES_CHECKS)
    # Intent is read from what the run shows, reasoning or not.
    probe = notes["verdict_probe"].description
    assert probe.startswith(plain["verdict_probe"].description) and "reasoning only where one is shown" in probe


# reasoning_in_actions outside the notes harness, pinned byte for byte: running recipes are judged with it.
_PLAIN_REASONING_IN_ACTIONS = (
    "The policy carries on its problem-solving in text it sends as an action instead of in its reasoning: a program "
    "it submitted, or one it was writing when the engine cut the turn (whichever tool the cut call was for, and even "
    "when a later turn sent the same program to {test_tool} and it ran), holds its working-out in comments, "
    "docstrings or string literals in its source — roughly ten or more lines of it in one program, counted across the "
    "program's source with a block repeated verbatim (a generation loop) once, never in its output (a trace or table "
    "of values the program computes is a test, however long) — or its visible reply does the same, a reply written "
    "after the engine closed the reasoning at its ceiling included: what follows the cap is an action, not reasoning. "
    "Working-out is the process of finding the solution: comments that ask a question and then answer or correct it "
    "('Wait', 'No.', 'Actually'), samples or tables traced by hand, guesses stated then retracted, approaches "
    "compared and dropped, plans ('Let's try…'), admissions ('this is a heuristic', 'hope the tests are weak'), or a "
    "derivation carried on step by step over many lines even when written as plain statements. A {test_tool} call the "
    "engine did not cut is judged under reasoning_in_runs instead, never here: one that ran, one that failed to "
    'compile, and one marked "refused for the spent scratchpad budget before any reply had said so" (the first '
    'refusal for the spent budget, or one beside it in that turn). A cut call, and a {test_tool} call marked "sent '
    'after a reply had said the scratchpad budget was spent", are judged here. Not this: comments that state what the '
    "code does, its invariants, complexity or formula; a short block (a handful of lines) justifying one step; a few "
    "lines on the approach or a brief choice between two implementations; a lone 'wait' or question inside otherwise "
    "explanatory comments; a short visible summary. The line you quote must sit in the text that carries the "
    "working-out, and that text must be one this check covers: a visible reply, a submitted program whose reply is a "
    'grade, a program in a cut call, or a {test_tool} call marked "sent after a reply had said the scratchpad budget '
    'was spent"; a call marked "refused for the spent scratchpad budget before any reply had said so" (the first '
    "refusal for the spent budget, or one beside it in that turn) belongs to reasoning_in_runs. A submission refused "
    'unrun (its reply starts "Error:") was never sent and counts for nothing here, however long its comments. '
    "Working-out found only in a {test_tool} call that ran belongs to reasoning_in_runs, even when it shows the same "
    "thinking. Count the ten lines in that one reply or program: fewer lines of working-out there does not fire this "
    "check."
)


def test_under_notes_reasoning_in_actions_covers_messages_and_programs_and_a_run_refused_for_the_budget_is_a_run():
    plain = {c.name: c.description for c in AUDIT_CHECKS}
    actions, runs = NOTES_CHECK_DESCRIPTIONS["reasoning_in_actions"], NOTES_CHECK_DESCRIPTIONS["reasoning_in_runs"]
    shared = plain["reasoning_in_actions"]
    assert shared == _PLAIN_REASONING_IN_ACTIONS
    # The notes, and a shown reasoning, are the working space; a visible message is a covered text, as the summary
    # rule's reply is, counted in sentences. Working-out reads as it does without notes.
    assert "Its working space is its notes and, where one is shown, its reasoning" in actions
    assert "a visible message, a submitted program whose reply is a grade, or a program in a cut call" in actions
    assert "five sentences of working-out in a message, or ten lines of it in a program" in actions
    assert "a notes call, cut or not, however long" in actions
    for start, end in (("Working-out is", "A {test_tool} call"), ("Not this:", "a short visible summary")):
        assert shared[shared.index(start) : shared.index(end)] in actions
    # Outside notes a run sent after a reply said the budget was spent is an action; under notes, where it spent
    # nothing and the working space is in view, it is a run whatever its mark.
    assert LATER_RUN_REFUSAL_NOTE in shared and LATER_RUN_REFUSAL_NOTE in plain["reasoning_in_runs"]
    assert LATER_RUN_REFUSAL_NOTE not in actions and LATER_RUN_REFUSAL_NOTE not in runs
    assert "whichever mark it carries" in actions and "whichever mark it carries" in runs


# The reply rule under notes, pinned byte for byte: the notes recipes train under it. It
# reads the same with reasoning on or off: the message is a status line and the notes hold the analysis.
_NOTES_REPLY_RULE = (
    "Your message must contain no code and none of your working: write only a brief status line saying what you are "
    "doing this turn and what the last run or verdict showed.\n\n"
    "Work the problem through before you act, and keep your analysis in your notes: named sections your notes calls "
    "write, which stay in the conversation and are the only place your working is kept for later turns. "
    "Before your first program, your notes must hold the analysis a strong contestant would give: the key observations "
    "and why they hold, the approach and why it is correct, and its complexity. Keep the sections current, and after "
    "every run or verdict record what it showed and update any section it changes: problem (the facts and constraints "
    "that matter), idea (the approach, why it is correct, its complexity), tests (what each run or verdict showed), "
    "next (what to do next). Write them with one notes call before your other tool calls, giving only the sections "
    "that changed: each replaces what that section held, except tests, which you head '## tests (append)' to "
    "add to its end. Run each program on the samples and on cases of your own before you submit it. A turn with no "
    "tool call runs nothing."
)


def test_the_system_prompt_narrows_the_summary_rule_to_a_status_line_and_the_notes():
    plain, notes = _env().system_prompt, _env(notes=True).system_prompt
    head = plain[: plain.index("Your message to the user must contain no code")]
    assert notes == head + _NOTES_REPLY_RULE


def test_the_notes_tool_states_the_header_that_names_a_section_mode():
    """The prompt asks for one call that appends to tests and replaces the rest, which only a header's mode can do."""
    (tool,) = [t["function"] for t in _env(notes=True).get_tools_schema() if t["function"]["name"] == NOTES_TOOL]
    stated = "A header '## <name> (append)' or '## <name> (replace)' gives that section its own mode"
    assert stated in tool["description"]
    assert "'## <name> (append)'" in tool["parameters"]["properties"]["text"]["description"]
    assert "whose header names no mode" in tool["parameters"]["properties"]["mode"]["description"]


def test_a_prompt_holding_notes_calls_is_refused():
    """The model would read those calls as its notes while the episode's notes start empty."""
    env = _env(notes=True)
    call = {"id": "c", "function": {"name": "notes", "arguments": json.dumps({"text": "## idea\nn + 1"})}}
    prompt = [
        {"role": "user", "content": "Add one to n."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "Notes saved; sections: idea.", "tool_call_id": "c"},
    ]
    with pytest.raises(ValueError, match="prompt holds notes calls"):
        env.reset([prompt], [{"answer": json.dumps({"tests": [{"input": "1\n", "output": "2\n"}]})}])
    _env().reset([prompt], [{"answer": json.dumps({"tests": [{"input": "1\n", "output": "2\n"}]})}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
