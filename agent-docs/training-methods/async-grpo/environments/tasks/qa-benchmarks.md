# QA Benchmark Environments

There are two registry names for question answering with rule-based rewards (`halo/environments/tasks/qa.py`). Both use native tool calls, so a tool-carrying variant needs a tool-call parser on the server ([Tool calls](../../episodes.md#tool-calls)).

| Name | Task | Shape |
|---|---|---|
| `qa_search` | Factual QA with web search (SimpleQA, GAIA, TriviaQA, PopQA) | A factory preset over `NativeToolUseEnvironment`: search tools, a research-assistant prompt, a required `answer` column |
| `exam_qa` | Multiple-choice or open-ended exams (MMLU-Pro, GPQA, MMLU, ARC) | `ExamQAEnvironment`, closed-book by default |

The shipped `exam_qa` recipes are `examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-exam-qa-full-ep4.yaml` and the Qwen4, Qwen3.8-Flash-Next, Inkling 2 and Muse Glimmer ones in their families' folders ([Shipped recipes](../../setup.md#shipped-recipes)).

## Configuration

```yaml
environment_type: qa_search   # or exam_qa
max_turns: 10                 # qa_search default 10, exam_qa 8
environment_kwargs:
  search_backend: duckduckgo
  include_python_tools: false
```

| Knob | Default | Effect |
|---|---|---|
| `search_backend` | auto | `serper`, `brave`, `tavily`, `keenable`, `duckduckgo`; auto picks by which API key is set, keyless DuckDuckGo last. Validated at construction |
| `include_python_tools` | `false` | `qa_search` only: adds the `python` REPL, in-process and restricted unless `HALO_SANDBOX_REPL=1` sends it to the selected [sandbox backend](../sandbox.md#choosing-a-backend) |
| `open_book` | `false` | `exam_qa` only: registers the search tool. Setting `search_backend` or a tool reward knob (`tool_success_reward`, `tool_error_penalty`, `tool_reward_cap`) closed-book raises |
| `system_prompt` | class prompt | Replaces the built-in instructions |

There is also a sixth backend, `mock`, which returns fabricated snippets and is refused unless you set `HALO_ALLOW_MOCK_SEARCH=1`. The results it returns earn `tool_success_reward`, so if you train on it, the policy learns that invented evidence works.

## Tools

- `web_search` takes a query and an optional `max_results` (5) and returns titles, snippets and URLs. It is always available on `qa_search`, and on `exam_qa` when `open_book` is set.
- `python` is available in `qa_search` when `include_python_tools` is set.

## Reward

Grading is all-or-nothing, 1 or 0 (`halo/rewards/graders/matching.py`), weighted by the reward's `environment` term ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)).

1. `exact_match` is case-insensitive and compares after normalization.
2. `numeric_match` checks every number in the response against the one value the expected answer states, so `$18` and `18 dollars` both expect 18. It uses `rtol=0.01` and `atol=1e-6`. `3,500` and `10\,000` are each read as one number. Percentages are divided by 100. If the gold is written as an integer, the band is capped at half a unit (0.5, or 0.005 for an integer percent), so it does not accept any other integer, and `895` is wrong for `902`. The capped band is half-open. A value exactly halfway rounds up and matches only one gold, so `902.5` is right for `903` but wrong for `902`. A non-finite gold matches nothing.

Below 2^53 in magnitude, a float can tell neighboring integer golds apart, and below about 7.0e15% it can do the same for integer percents. A gold that a dataset rounded to an integer is graded as exact too, so `1497` is marked wrong for `1500 J`. In the train split of WebInstruct-verified, 4,734 of the 62,688 `Float` golds that state one finite value are written as integers.

There is no fuzzy or substring matcher, because "7" must not match "17".

Online GRPO's `accuracy` term grades the same row differently, by a strict boxed exact match that splits `####` and strips `,` and `$` ([Online GRPO → Rewards](../../../grpo/online.md#rewards)).

### One committed value

The response must commit to one value. These grade 0:

- a hedge (`7 or 8`);
- a correct answer restated with other numbers (`7, since 3 + 4 = 7`);
- a number inside arithmetic, a power, root, constant or function (`1/2`, `10^3`, `\sqrt{2}`, `2\pi`, `log 2`), or joined to a variable (`1/x`, `n+1`);
- a stated bound (`x < 3`).

A power after a letter is a unit exponent, as in `9.8 m/s^2`, and a digit after a letter is part of a token,
as in `H2O`, so neither is treated as an operand. A number before a letter is read as a number followed by a
unit, so `2x` is not caught, and neither are word forms like `square root of 2`. An exponent belongs to its
number whether its sign is positive or negative (`1.5e+3`, `1.5e-3`), but `2e + 3`, with spaces, is treated as
an expression.

### Normalization

- Normalization handles `\boxed{42}`, a lone `**42**`, and leading "The answer is" or "Therefore". Several bold spans (`**7** or **8**`) are still treated as a hedge.
- It takes the rightmost `\boxed{...}` and matches braces by depth, so it handles `\boxed{\frac{1}{2}}`.
- It does not split a GSM8K-style `#### N` suffix. If your `answer` column has this, reduce it to the final value before training.

### Multiple choice

If a row has `choices`, `exam_qa` switches to letter grading and appends the choices to the prompt, each one prefixed with its letter. A choice that is already labeled with its own letter (`"B: Jupiter"`) is shown as written. More than ten choices are refused.

- The letter (A–J) is extracted from the response and compared to the expected one. The following forms are tried in order, and the first one present is used: "The answer is A" or `The answer is \boxed{A}`, "Answer: A" or "**Answer:** A" at the end of a line, `\boxed{A}`, "(A)", "A.", "Option A", and a bare "A". If several "answer is" forms name a letter, the last one is used, even if it is in a condition or on a wrong option: "The answer is A. If the answer is C, the units would not match." and "The answer is A. A common wrong answer is C." are both read as C.
- In prose, only an uppercase letter standing alone counts, so "the answer is a tie" and "the answer is definitely C" do not name a choice. After "Answer:", only a letter that ends its line counts, so "Answer: A close look…", "Answer: I, II and III" and "Answer: H2O" do not name a choice, and "Answer: B - Jupiter" is not read. A boxed, bracketed or bare letter may be lowercase.
- `answer` can be that letter, or a 0-based int index into `choices`, which is how MMLU ships it.
- A digit string raises. If you use ARC, which has numeric `answerKey` labels (`"1"`–`"5"`, 1-based), convert
  them to letters when you prepare the data.
- Anything else raises at the start of the episode, including an index that is out of range.

## Dataset

```json
{"prompt": "What year was the Eiffel Tower completed?", "answer": "1889"}
{"prompt": "Largest planet?", "answer": "B", "choices": ["A: Mars", "B: Jupiter", "C: Saturn"]}
```

- Name `choices` in `context_fields` (training) or `--context_fields choices` (eval), or it never reaches the environment.
- `answer` is required for both environments (`requires_answer`).

## Evaluation

```bash
python scripts/environments/inference/eval_env.py --env_type exam_qa \
    --dataset <hub-id-or-dir> --split test --prompt_field question --answer_field answer \
    --context_fields choices --group_by subject \
    --base_url http://localhost:8000/v1 --model <served-name> --num_examples 100
```

[Evaluation](../../evaluation.md) covers the flags, output files and the `--training_config` contract.

## Related pages

- [Native Tool-Use](../protocols/native-tool-use.md) is the protocol both environments run on.
- [Code Contests](code-contests/README.md) covers hidden-test competitive programming.
- [Environments](../README.md) covers the registry and `environment_kwargs`.
