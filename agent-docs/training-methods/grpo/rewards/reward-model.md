# Served Reward Model

A `reward_model` term scores with a `*ForSequenceClassification` or `*ForRewardModel` checkpoint served on its
own vLLM or SGLang server in pooling mode, separate from the rollout server. It works on both the online and
environment arms.

The scorer renders the conversation with the `tokenizer`'s chat template and adds no special tokens. It maps the head's logit to `sigmoid((logit − logit_shift) / logit_scale)`. On the online arm it renders the original conversation, not TRL's generation prompt.

## Serving

| Backend | Serve | Route |
|---|---|---|
| `vllm` | `vllm serve <model> --runner pooling` (`--convert classify` for a decoder checkpoint vLLM does not map to a classification head) | `POST /classify` with the rendered text, `add_special_tokens: false`, `use_activation: false`; reads `probs[label_index]` |
| `sglang` | `python -m sglang.launch_server --model-path <model> --is-embedding` | `POST /classify` with the token ids; reads `embedding[label_index]` |

You cannot use TRL's in-process path from the YAML, but you can from the online trainer's API.
There, a model id in `reward_funcs` loads a classification head into trainer memory on every rank.

## Options

| Option | Default | Effect |
|---|---|---|
| `url` | — | The server root, without `/v1` |
| `model` | — | The served model; also the default `tokenizer` |
| `backend` | `vllm` | `vllm` or `sglang` ([Serving](#serving)) |
| `tokenizer` | `model` | Whose chat template renders the conversation |
| `label_index` | `0` | The head output read as the logit |
| `logit_shift`, `logit_scale` | `0.0`, `1.0` | The sigmoid mapping above |
| `view` | `final` | `final` is the prompt plus one assistant message with the final answer (empty if the episode did not deliver one, never its last turn). `full` is every turn. `digest` is refused. |
| `batch_size` | `8` | Rows per request |
| `max_concurrency` | `4` | Requests in flight per scorer |
| `request_timeout` | `60` s | Per request |
| `on_error` | `invalid` | [Outages](README.md#outages) |

The raw logit logs as `reward_model/<name>/logit`, and the verdict rate as `reward_model/<name>/scored`.

## Requests

The request is sent to `url` without an authentication header and is not retried. If it times out, fails to
connect, returns an error status or returns a malformed reply, every completion in that batch (`batch_size`
of them) is left without a score. `on_error` decides how these are counted ([Outages](README.md#outages)).
