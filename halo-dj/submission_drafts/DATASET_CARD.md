---
license: cc-by-nc-sa-4.0
tags: [halo, white-circle-halo-competition, playlist, music]
---

# HALO DJ playlist dataset

Made for the **White Circle Halo Competition** (track ft-hf). Write-up: TODO Space link.

Each example pairs a real music request with 30 real candidate songs; the model returns the best-fitting songs as a JSON playlist, so it can never invent a song.

## Sources

- **Songs:** 18,486 tagged songs from [MTG-Jamendo](https://github.com/MTG/mtg-jamendo-dataset) (title, artist, mood and genre tags, no audio), CC BY-NC-SA 4.0.
- **Requests:** 22,338 real mood or situation requests from [JAMSessions](https://zenodo.org/records/15968495) (RecSys 2025), filtered from its 87,453 unique requests, CC BY-SA 4.0.

## How an example is built

For each request, `build_dataset.py` picks 30 candidates: songs that fit the mood, genre traps and wrong-mood distractors. The gold playlist follows fixed rules: right mood and situation, wished genre preferred, avoided genre never, at most 2 songs per artist. DPO pairs contrast the gold playlist with a copy broken in one way (wrong mood, duplicate, invented song, wrong count, too many songs by one artist).

## Clean and fair splits

- Song names fixed, artist spelling variants merged, duplicate song versions marked, every tag checked against the official vocabulary.
- Train, validation and test use different artists (70/10/20), and reworded requests (cosine ≥ 0.9) were removed from validation and test.
- Automatic checks after every build: **0 shared requests, songs or artists** between any two splits.

| Split | Examples | Real requests |
| --- | --- | --- |
| Train | 3,000 (or 6,000) | 81.5% (64.2%) |
| Validation | 300 | 72.0% (80.7%) |
| Test | 300 | 78.0% (79.0%) |

Examples are about 1,500 tokens long (max 1,820).

## Models and limits

JAMSessions requests were expanded by its authors with DeepSeek-R1-Distill-Qwen-7B; template request phrasings were written with Claude Opus 5.5 (Claude app); no model is called when the dataset is built. Gold playlists come from tag rules, not human taste, and the model sees metadata only, not audio. The full data section has all details.

Files: sft_train / sft_val, dpo_train / dpo_val, eval_train (GRPO prompts), eval_val (checkpoint selection),
eval_test (final scores, never trained on).

License: track metadata comes from MTG-Jamendo (CC BY-NC-SA 4.0), so this dataset is shared under the same
license. The requests come from JAMSessions (CC BY-SA 4.0).
