---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
tags: [halo, white-circle-halo-competition, playlist, music, lora, grpo]
---

# HALO DJ (Qwen3-4B)

Made for the **White Circle Halo Competition** (track ft-hf). Write-up: TODO Space link.

Qwen3-4B-Instruct-2507 post-trained with Halo (LoRA SFT, then offline GRPO), merged into full weights. Given a
music request and a list of candidate tracks, it returns a playlist of exactly n tracks as JSON, using only the
candidates, avoiding the genre the listener excludes and keeping at most 2 tracks per artist.

| eval_test (300 requests, 3 seeds) | base | this model |
|---|---|---|
| follows every rule | 53.3 | 74.9 |
| right mood | 82.8 | 98.1 |
| matches reference playlist | 60.4 | 88.0 |
| preferred genre | 67.3 | 62.5 |

Prompt format: the chat messages in the dataset's `prompt` column (TODO dataset link). Code: TODO public fork.
Limits: candidates must be given in the prompt; tested on English requests and Jamendo metadata only.
