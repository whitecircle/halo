# General-check samples

Fixed random samples (seed 0) of public test sets, used only for evaluation by `evaluation/general_check.py`.
They are never used for training. Do not add them to any training data (contamination gate).

| file | source | license | items |
|---|---|---|---|
| ifeval.jsonl | IFEval `input_data.jsonl`, google-research/google-research `instruction_following_eval` | Apache-2.0 | 200 (prompts using `language:response_language` left out: that check needs langdetect) |
| mmlu.jsonl | MMLU test split (Hendrycks et al.), via FranxYao/chain-of-thought-hub `MMLU/data/test` | MIT | 285 (5 per subject, 57 subjects) |
| gsm8k.jsonl | GSM8K test, openai/grade-school-math | MIT | 250 |
| bfcl.jsonl | BFCL v4 `simple_python` + possible answers, ShishirPatil/gorilla `berkeley-function-call-leaderboard` | Apache-2.0 | 200 |
