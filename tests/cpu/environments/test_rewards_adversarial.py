#!/usr/bin/env python
"""Adversarial edge cases for rule-based rewards: numeric and exact matching against distractors, multiple-choice
letter extraction, and RLRR degenerate groups, which must yield finite advantages."""

import re
import time

import numpy as np
import pytest

from halo.configs.grpo import RLRRConfig
from halo.environments.tasks.qa import MULTIPLE_CHOICE_LETTERS, ExamQAEnvironment, multiple_choice_match
from halo.rewards.graders.matching import (
    exact_match,
    extract_last_boxed,
    is_correct_answer,
    normalize_text,
    numeric_match,
)
from halo.trainers.grpo.objective.relative_rewards import rlrr_advantages


def test_boxed_extraction_survives_nested_braces():
    """A first-closing-brace match truncates a nested fraction, so a correct answer grades as wrong with no error."""
    assert extract_last_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_last_boxed(r"\boxed{\frac{\sqrt{3}}{2}}") == r"\frac{\sqrt{3}}{2}"
    assert normalize_text(r"the answer is \boxed{\text{Nov}}") == r"\text{nov}"


def test_boxed_extraction_takes_the_last_box():
    """Reasoning traces box intermediate results; the final box is the answer."""
    assert extract_last_boxed(r"first \boxed{5} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert normalize_text(r"\boxed{5} ... \boxed{7}") == "7"


def test_boxed_extraction_handles_unterminated_and_missing_boxes():
    """A completion truncated mid-box must not raise or return a fragment."""
    assert extract_last_boxed(r"\boxed{1+2") is None
    assert extract_last_boxed("no box here") is None
    assert extract_last_boxed(r"\boxed{42} then \boxed{\frac{1") == "42"


def test_boxed_extraction_ignores_escaped_braces():
    """Escaped braces are literal LaTeX; counting them as depth would end the scan early."""
    assert extract_last_boxed(r"\boxed{\{1,2\}}") == r"\{1,2\}"
    assert extract_last_boxed(r"\boxed{\}}") == r"\}"


def test_boxed_extraction_survives_a_doubled_backslash():
    """Escaped LaTeX, routine from JSON-trained models, must still be found: skipping a backslash pair blindly would
    swallow the token's own backslash."""
    assert extract_last_boxed(r"\\boxed{42}") == "42"
    assert extract_last_boxed(r"\\\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert normalize_text(r"answer: \\boxed{paris}") == "paris"


def test_empty_box_is_not_an_answer():
    """An empty box carries no answer, so an earlier real box wins and a lone one extracts nothing."""
    assert extract_last_boxed(r"\boxed{42} \boxed{}") == "42"
    assert extract_last_boxed(r"\boxed{}") is None
    assert extract_last_boxed(r"\boxed{   }") is None
    # normalize_text keeps the surrounding text when nothing extractable is boxed.
    assert normalize_text(r"hello \boxed{}") == r"hello \boxed{}"


def test_boxed_extraction_is_linear_in_completion_length():
    """Degenerate rollouts repeat the box opener thousands of times. The budget is ~300x the linear cost and ~150x
    below the quadratic one, so it separates the two without failing on a loaded CI box."""
    start = time.monotonic()
    assert extract_last_boxed("\\boxed{" * 50000) is None
    assert extract_last_boxed("\\boxed{" * 50000 + "x}") == "x"
    assert time.monotonic() - start < 5.0


def test_numeric_match_leading_distractor_names_two_values():
    """A distractor before the real answer names a second value, so the prediction commits to neither, though its
    last number is right."""
    assert numeric_match("I tried 42 but the answer is 7", "7") is False


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("3,500", "3500"),  # thousands grouping reads as one number, on either side
        ("3500", "3,500"),
        ("1,000", "1000"),
        ("$1,000,000", "1000000"),
        ("1{,}000", "1000"),  # braces only group
        (r"10\,000", "10000"),  # LaTeX thin-space grouping
        ("The answer is 110", "110"),
        ("x = 5", "5"),
        ("5 apples", "5"),
        ("$5/hour", "5"),  # a word after the operator is a unit, not a variable
        ("9.8 m/s", "9.8"),
        ("50%", "0.5"),
        ("0.5", "50%"),
        ("50% (0.5)", "0.5"),  # one value, restated
        ("3.000001", "3.0"),  # within rtol
        ("1e3", "1000"),
        ("1.5e+3", "1500"),  # an exponent written with its plus is one number
        ("1500", "1.5e+3"),
        ("9.015E+2", "901.5"),
        ("3.e+2", "300"),
        ("5.", "5"),
        ("9.8 m/s^2", "9.8"),  # a ^n after a letter is a unit exponent
        ("5 m^{2}", "5"),
        ("5 m^(2)", "5"),
        ("5 m**2", "5"),
        ("5 m²", "5"),
        ("9.8 m s⁻²", "9.8"),
        ("5 m2", "5"),  # a number glued to a letter or digit is part of a token
        ("5 mol of C12H22O11", "5"),
        ("x_1 = 5", "5"),
        ("答案是42", "42"),  # only a Latin letter glues, so CJK text needs no space
        ("x = -5", "-5"),
        ("-5", "-5"),
        ("answer -> 7", "7"),  # an arrow is no bound
        ("x => 7", "7"),
        ("5 log entries", "5"),  # a function name without an argument is a word
        (r"\boxed{42}", "42"),
        ("+5", "5"),
        ("\N{MINUS SIGN}5", "-5"),  # a dash-like sign is a minus
        ("\N{FULLWIDTH HYPHEN-MINUS}5", "-5"),
        (r"x \approx 3.14", "3.14"),  # a relation that states the value
        (r"90^\circ", "90"),
        (r"\displaystyle 5", "5"),  # formatting-only LaTeX
        (r"\textit{5}", "5"),
        (r"\textsf{5}", "5"),
        (r"\texttt{5}", "5"),
        (r"\mathit{5}", "5"),
        (r"\mathsf{5}", "5"),
        (r"\num{10000}", "10000"),
    ],
)
def test_numeric_match_accepts_one_stated_value(predicted, expected):
    assert numeric_match(predicted, expected) is True


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("1/2", "1"),  # the leading number of an expression is not its value
        (r"\boxed{\frac{1}{2}}", "1"),
        (r"\frac{3}{4}", "3"),
        ("3,500", "3"),
        ("1,2345", "12345"),  # grouping only in the strict form
        ("1,2345", "1234"),
        (r"1\,2345", "12345"),
        ("2x+1", "2"),
        ("1/x", "1"),  # an operand of a one-letter variable
        ("x/2", "2"),
        ("2^n", "2"),
        ("10^3", "10"),
        ("2024-01-01", "2024"),
        ("2+2", "2"),  # operands, even when each one equals the expected value
        ("2 +2", "2"),  # a sign right after an operand is the operator
        (r"2 \times 2", "2"),
        ("2×2", "2"),
        ("2\N{DOT OPERATOR}2", "2"),
        ("2\N{ASTERISK OPERATOR}2", "2"),
        ("$5 + $5", "5"),
        ("10²", "10"),  # a power after a digit
        ("10⁻³", "10"),
        (r"\sqrt{2}", "2"),
        ("√2", "2"),
        ("∛8", "8"),
        ("∜16", "16"),
        ("sqrt(2)", "2"),
        ("log 2", "2"),
        ("log_2 8", "8"),
        ("5 squared", "5"),
        ("2 cubed", "2"),
        ("±5", "5"),
        ("∓5", "5"),
        ("(5, ∞)", "5"),
        ("e^2", "2"),  # a letter's exponent is no value, and nothing else is left
        (r"x \le 3", "3"),  # a bound, not the value
        ("x < 3", "3"),
        ("x > 3", "3"),
        ("x <= 3", "3"),
        ("x >= 3", "3"),
        ("x != 3", "3"),
        ("x ≤ 3", "3"),
        ("≥ 3", "3"),
        ("x ≠ 3", "3"),
        ("2e + 3", "2000"),  # spaced, so two operands and not an exponent
        ("e+3", "3"),
        ("v2", "2"),  # part of a token
        ("-5", "5"),
        ("\N{EN DASH}5", "5"),
        ("5\N{EN DASH}7", "5"),  # a range
        ("7 or 8", "7"),  # a hedge names two values
        ("**7** or **8**", "7"),  # several bold spans hedge too
        ("1,2,3", "1"),
        ("7, since 3 + 4 = 7", "7"),  # a response must commit to one value, working included
        ("110", "11"),  # a number, not a substring
        ("3.5", "3.0"),
        ("3.5", "3,500"),
        ("no numbers here", "42"),
    ],
)
def test_numeric_match_rejects_expressions_and_hedges(predicted, expected):
    assert numeric_match(predicted, expected) is False


@pytest.mark.parametrize(
    ("predicted", "expected"),
    [
        ("895", "902"),  # inside the 1% band, but another integer
        ("990", "999"),
        ("1008", "999"),
        ("101", "100"),
        ("2017", "2016"),
        ("49%", "50%"),
        ("201%", "200%"),  # an integer percent caps at 0.005, inside the 1% band
    ],
)
def test_numeric_match_pays_an_integer_gold_no_other_integer(predicted, expected):
    assert numeric_match(predicted, expected) is False
    assert is_correct_answer(predicted, expected) is False


@pytest.mark.parametrize(
    ("predicted", "expected", "verdict"),
    [
        ("902.4", "902", True),  # rounds to the integer gold
        ("902.6", "902", False),
        ("901.9999999", "902", True),  # float noise
        ("50.4%", "50%", True),
        ("75.6%", "75%", False),  # 0.006 off, inside the 1% band and past the 0.005 cap
        ("10.4", "10", False),  # a 1% band narrower than half a unit is kept
        ("4.0033", "4.003334361", True),  # a gold with a decimal point keeps the 1% band
        ("0.54", "0.5", False),
        ("12", "12.1", True),
        ("895", "902.0", True),  # a decimal gold keeps the 1% band past 0.5
        ("124.5", "123.45", True),
        ("1010", "1e3", True),  # so does one with an exponent
    ],
)
def test_numeric_match_caps_only_a_gold_written_as_an_integer(predicted, expected, verdict):
    assert numeric_match(predicted, expected) is verdict


@pytest.mark.parametrize(
    ("predicted", "expected", "verdict"),
    [
        ("902.5", "902", False),  # the upper edge of an integer gold is outside
        ("902.5", "903", True),  # the lower edge is inside, so a halfway value pays one gold
        ("901.5", "902", True),
        ("70.5%", "70%", False),  # an integer percent, where the offset carries float error
        ("69.5%", "70%", True),
        ("49.5%", "50%", True),
        ("50.5%", "50%", False),
        ("0.705", "70%", False),
        ("56.5%", "56%", False),  # here the offset falls just under half a unit, so the upper allowance decides
        ("56.5%", "57%", True),
        ("0.9949999999999994", "99%", True),  # 99% and 100% read one allowance at the edge they share, just under 1.0
        ("0.9949999999999994", "100%", False),
        ("140737488355327.4", "140737488355327", True),  # neighboring golds share an edge's allowance
        ("140737488355327.4", "140737488355328", False),
        ("1000000000000000.4", "1000000000000000", True),  # a plain integer's offset is exact, so no allowance
        ("1000000000000000.4", "1000000000000001", False),
        ("1000000000000000%", "1000000000000000%", True),  # the allowance is capped below the band
    ],
)
def test_numeric_match_half_open_band_at_half_a_unit(predicted, expected, verdict):
    assert numeric_match(predicted, expected) is verdict


@pytest.mark.parametrize("predicted", ["5", "1.26765e430", "inf"])
def test_numeric_match_rejects_a_non_finite_gold(predicted):
    assert numeric_match(predicted, "1.26765e430") is False


def test_a_non_finite_gold_grades_a_finite_answer_wrong():
    assert is_correct_answer("5", "1e309") is False


@pytest.mark.parametrize(
    ("predicted", "expected", "verdict"),
    [
        ("18", "$18", True),  # the expected answer is read like a prediction
        ("18", "18 dollars", True),
        ("5", "5 apples", True),
        ("-5", "\N{MINUS SIGN}5", True),
        ("2", "1+1", False),  # an expected expression or hedge states no one value
        ("7", "7 or 8", False),
    ],
)
def test_numeric_match_reads_the_expected_answer_like_a_prediction(predicted, expected, verdict):
    assert numeric_match(predicted, expected) is verdict


@pytest.mark.parametrize(
    ("predicted", "expected", "verdict"),
    [
        pytest.param("9" * 100_000, "5", False, id="digit-run"),
        pytest.param("0." + "3" * 100_000, "0.333", True, id="decimal-run"),
        pytest.param("1 " * 25_000, "1", True, id="spaced-ones"),
        pytest.param("1" + ",000" * 16_000 + "0", "5", False, id="group-chain-then-digit"),
        pytest.param("1" + ",000" * 16_000 + ",00", "5", False, id="group-chain-then-short-group"),
        pytest.param(",".join(str(100 + i % 900) for i in range(16_000)) + ",1000", "5", False, id="3-digit-list"),
        pytest.param("5", "9" * 16_000 + "x", False, id="expected-digit-run"),
    ],
)
def test_numeric_match_parses_degenerate_input_within_budget(predicted, expected, verdict):
    """Each input parses in tens of milliseconds; a backtracking pattern takes 6-8 s, so the 1 s budget fails it in
    seconds and does not hang the suite. The budget is the thread's CPU time: a stalled xdist worker runs the wall
    clock past it."""
    start = time.thread_time()
    assert numeric_match(predicted, expected) is verdict
    assert time.thread_time() - start < 1.0


@pytest.mark.parametrize(
    ("predicted", "verdict"),
    [
        ("The capital is **Paris**.", True),  # a lone bold span is the answer
        ("**Paris** or **London**", False),  # several are a hedge
        ("**Answer:** Paris", True),  # a lone label is not the answer
        ("**Final answer**: Paris", True),
    ],
)
def test_exact_match_reads_only_a_lone_bold_span_as_the_answer(predicted, verdict):
    assert exact_match(predicted, "Paris") is verdict
    assert numeric_match(predicted.replace("Paris", "5").replace("London", "6"), "5") is verdict


def test_multiple_choice_extracts_from_phrase():
    assert multiple_choice_match("Although A is wrong, answer is B", "B") is True


def test_multiple_choice_no_startswith_fallback():
    assert multiple_choice_match("Apple", "A") is False


def test_multiple_choice_paren_and_invalid_expected():
    assert multiple_choice_match("The correct option is (C).", "C") is True
    assert multiple_choice_match("answer is A", "AB") is False


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("The answer is definitely C", "D"),
        ("The answer is clearly B", "C"),
        ("The answer is a tie, so B", "A"),
        ("I pick this option because it fits: C", "B"),
        ("The largest, i.e. the gas giant, is B", "I"),
        ("E.g. Jupiter, the largest planet", "E"),
    ],
)
def test_multiple_choice_reads_no_choice_out_of_a_word(response, expected):
    """A word after the answer phrase starting with the expected letter, the article a, i.e. and E.g. would each pay
    that choice."""
    assert multiple_choice_match(response, expected) is False


def test_multiple_choice_reads_a_marked_up_or_bracketed_letter():
    assert multiple_choice_match("The answer is Jupiter (B)", "B") is True
    assert multiple_choice_match("The answer is: **B**", "B") is True
    assert multiple_choice_match("(b)", "B") is True
    assert multiple_choice_match("c", "C") is True


@pytest.mark.parametrize(
    "response",
    [
        "Answer: B",
        "answer: B",
        "Final answer: B",
        "Jupiter is the largest planet.\n\nAnswer: B",
        "**Answer:** B",
        "**Final Answer**: B",
        "Answer: **B**",
        "Answer: (B)",
        "Answer: B\nJupiter is the largest planet.",
        "The final answer is $\\boxed{B}$",
        "\\boxed{\\text{B}}",
        "\\boxed{b}",
    ],
)
def test_multiple_choice_reads_an_answer_label_and_a_boxed_letter(response):
    """The final-answer forms the open-ended grader reads, read by the letter grader too."""
    assert multiple_choice_match(response, "B") is True
    assert multiple_choice_match(response, "C") is False


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Answer: Jupiter", "J"),
        ("Answer: a", "A"),
        ("Answer: a tie", "A"),
        ("Answer: A tie", "A"),
        ("Answer: I think it is C", "I"),
        ("Answer: I\u2019m fairly sure it is C", "I"),
        ("Answers: B and C are both wrong", "B"),
        ("Answer: A. Rereading it, the answer is B", "A"),
        ("Answer: A/B", "A"),
        ("Answer: **A** or **B**", "A"),
        ("Answer: H2O", "H"),
        ("Answer: B - Jupiter", "B"),
    ],
)
def test_multiple_choice_answer_label_reads_no_choice_out_of_prose(response, expected):
    """A lowercase letter, a word, an article or a pronoun after the label, a hedge, a number, a letter the line goes
    on past, a plural label, and a label "the answer is" overrules name no choice."""
    assert multiple_choice_match(response, expected) is False


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("Answer: I, II and III are all true, so (D)", "D"),
        ("Answer: A, B and C are all incorrect; the right one is (D).", "D"),
        ("Answer: A NASA probe measured it, so (B).", "B"),
        ("Answer: B12 deficiency, choice (C)", "C"),
        ("Answer: E. coli, which is choice (B)", "B"),
        ("Step 1: \\boxed{A} for part one.\nAnswer: (B)", "B"),
    ],
)
def test_multiple_choice_answer_label_keeps_the_letter_a_reply_names_after_it(response, expected):
    """A label leading a list, a word or a number takes no place from the letter named after it, and a label ending its
    line outranks a boxed letter earlier in the reply."""
    assert multiple_choice_match(response, expected) is True


def test_multiple_choice_reads_past_an_answer_label_that_opens_a_sentence():
    """An "Answer:" heading over a sentence must not take the place of the letter the sentence names."""
    assert multiple_choice_match("Answer: A close look at the options shows C.", "C") is True
    assert multiple_choice_match("Answer: I would pick (D)", "D") is True


def _letters_read(response: str) -> list[str]:
    return [letter for letter in MULTIPLE_CHOICE_LETTERS if multiple_choice_match(response, letter)]


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        pytest.param(
            "The correct answer is:  \n**C. Prince Edward**\n\n"
            "Explanation: After Prince Charles, the next in line to the British throne is his son, Prince William. "
            "However, Prince William is the second in line, and Prince Edward is the third. "
            "But the question asks who is next in line *after* Prince Charles.\n\n"
            "Prince Charles's heir is **Prince William**, not Prince Edward.\n\n"
            "Therefore, the correct answer is:  \n**A. Prince William**\n\n"
            "Final answer: **A**",
            "A",
            id="issue-reply",
        ),
        pytest.param("The answer is C.\n\nOn a second look, the answer is A.", "A", id="issue-short-reply"),
        pytest.param("The answer is A.\n\nOn a second look, the answer is C.", "C", id="earlier-letter-dropped"),
        pytest.param("The answer is B. Wait, the answer is D. No, the answer is C.", "C", id="three-statements"),
        pytest.param("If the answer is C, the units would not match. So the answer is A.", "A", id="condition-first"),
        pytest.param("The Answer is B. Rechecking, the ANSWER IS D.", "D", id="phrase-in-any-case"),
        pytest.param(r"The answer is \boxed{A}. Rechecking, the answer is \boxed{B}.", "B", id="boxed"),
        pytest.param(r"The answer is A. Rechecking, the answer is $\boxed{\text{b}}$.", "B", id="boxed-math"),
        pytest.param("The answer is A. Rechecking, the answer is:\n\n\\[\n\\boxed{(B)}\n\\]", "B", id="boxed-display"),
        pytest.param(r"The answer is A, because the answer is \boxed{C_2H_5OH}.", "A", id="boxed-formula"),
    ],
)
def test_multiple_choice_reads_the_last_answer_is(response, letter):
    """A reply that names a letter and reasons on to another is graded on the later one."""
    assert _letters_read(response) == [letter]


@pytest.mark.parametrize(
    ("response", "letter"),
    [
        ("The answer is C. On a second look, the answer is d.", "C"),
        ("The answer is B, unless the answer is a tie.", "B"),
        ("The answer is B. Nobody can say the answer is definitely C.", "B"),
        ("The answer is not C. Checking each option again, the answer is A.", "A"),
    ],
)
def test_multiple_choice_reads_the_last_answer_is_that_names_a_choice(response, letter):
    """An "answer is" before a lowercase letter or a word names no choice and never displaces one that does."""
    assert _letters_read(response) == [letter]


@pytest.mark.parametrize(
    "response",
    [
        "The answer is B.\n\nJupiter is the largest planet.\n\nAnswer: **D**",
        "Answer: D\nRereading it, the answer is B.",
    ],
)
def test_multiple_choice_answer_is_outranks_an_answer_label_on_either_side(response):
    assert _letters_read(response) == ["B"]


@pytest.mark.parametrize(
    "response",
    [
        "The answer is A. If the answer is C, the units would not match.",
        "The answer is A. A common wrong answer is C, which confuses mass with weight.",
    ],
)
def test_multiple_choice_reads_a_later_answer_is_in_a_condition_or_on_a_wrong_option(response):
    """Reading the last "answer is" lets a later condition or a remark on a wrong option decide."""
    assert _letters_read(response) == ["C"]


def test_multiple_choice_rejects_an_index_expected_answer():
    """Coercing an index here would guess at a choice ordering the matcher cannot see; the conversion is
    ``ExamQAEnvironment._expected_choice_letter``'s."""
    for index in ("0", "1", 1, "3"):
        assert multiple_choice_match("The answer is B", index) is False


def test_exam_prompt_states_the_full_graded_letter_range():
    """Naming A to D on a 10-choice MMLU-Pro row steers the model off every E-J option."""
    prompt = ExamQAEnvironment.EXAM_SYSTEM_PROMPT.format(search_instruction="")
    named = set(re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", prompt))

    assert MULTIPLE_CHOICE_LETTERS[0] in named, prompt
    assert MULTIPLE_CHOICE_LETTERS[-1] in named, prompt
    assert named <= set(MULTIPLE_CHOICE_LETTERS), sorted(named - set(MULTIPLE_CHOICE_LETTERS))


def test_empty_prediction_does_not_validate():
    assert is_correct_answer("", "the expected answer") is False


def test_rlrr_all_tied_group_std_normalize_no_nan():
    """Zero shaped-reward variance with std_normalize=True: the eps guard keeps advantages finite and ~0."""
    cfg = RLRRConfig(mode="hrr", std_normalize=True, correctness_clip=False, length_rerank=False)
    rewards = [1.0, 1.0, 1.0, 1.0]
    adv = rlrr_advantages(rewards, cfg)  # all above correctness_threshold -> all correct
    assert adv.shape == (4,)
    assert np.all(np.isfinite(adv)), f"non-finite advantages: {adv}"
    assert np.allclose(adv, 0.0, atol=1e-3), f"tied group should give ~0 advantage, got {adv}"


def test_rlrr_single_element_group_zero_advantage():
    """A group of one is its own mean -> advantage 0 (no relative signal)."""
    cfg = RLRRConfig(mode="prr", correctness_clip=False)
    adv = rlrr_advantages([0.7], cfg)
    assert adv.shape == (1,)
    assert np.all(np.isfinite(adv))
    assert float(adv[0]) == 0.0


def test_rlrr_empty_group_returns_empty():
    cfg = RLRRConfig()
    adv = rlrr_advantages([], cfg)
    assert adv.shape == (0,)


def test_rlrr_distinguishes_within_correct_group_by_length():
    """HRR keeps signal alive when every response is correct: with length re-rank,
    the SHORTER correct response gets the higher advantage (conciseness preference)."""
    cfg = RLRRConfig(mode="hrr", tau=0.1, lam=10.0, correctness_clip=False, length_rerank=True)
    adv = rlrr_advantages([1.0, 1.0], cfg, lengths=[5, 500])
    assert np.all(np.isfinite(adv))
    assert adv[0] > adv[1], f"shorter correct response should rank higher: {adv}"
    assert not np.allclose(adv, 0.0), "length re-rank must produce a non-zero relative signal"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
