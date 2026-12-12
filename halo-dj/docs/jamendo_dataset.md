# DJ model – dataset (Jamendo songs + real JAM user requests)

**2026-12-09 audit:** see [validation results and blockers](jamendo_validation.md). Original datasets are preserved. A separate filtered variant has 2,326 training rows; it removes the shared artist identity and high-similarity requests. The older zero-artist-overlap claim below applied only to exact display names. Competition licensing and actual Halo runtime compatibility remain unverified.

**Task:** a user asks for music ("calm songs for studying, no rock, 8 tracks"). The model gets exactly 30 candidate songs from the MTG-Jamendo catalogue and must return the best N as JSON. It may only pick from the candidates, so it can't invent songs.

This is a **metadata-based playlist recommendation** task: the model sees titles, artists, mood tags and genre tags, not the audio. It selects songs; it does not do DJ-style sequencing (ordering for musical flow).

## Files
| File | What | Rows |
|---|---|---|
| `jamendo_catalogue.jsonl` | 18,486 cleaned Jamendo songs: title, artist, album, duration, mood + genre tags, URL, duplicate info | 18,486 |
| `build_catalogue.py` | Builds and cleans the catalogue from the MTG-Jamendo files | |
| `catalogue_report.json` | Counts of what the cleaning changed | |
| `data/sft_train.jsonl` / `sft_val.jsonl` / `sft_test.jsonl` | SFT rows, Halo format `{"prompt": [system, user, assistant]}` | 3,000 / 300 / 300 |
| `data/dpo_train.jsonl` / `dpo_val.jsonl` / `dpo_test.jsonl` | DPO rows, Halo format `{"prompt", "chosen", "rejected"}` | 3,000 / 300 / 300 |
| `data/eval_val.jsonl` | **Validation** prompts + labels: use during training to pick the best checkpoint | 300 |
| `data/eval_test.jsonl` | **Test** prompts + labels: use only once, for the final scores | 300 |
| `data_full/sft_train.jsonl`, `dpo_train.jsonl` | Comparison variant: train requests drawn from **all** cleaned queries (`jam_mapped.jsonl`). Use with the same `data/*_test.jsonl` | 3,000 each |
| `jam_filter.py` | Filters the 87,453 JAMSessions queries to mood/situation requests, labels mood + genre, removes duplicates, balances moods | |
| `jam_mapped.jsonl` | All cleaned queries (no duplicates, genre or `unspecified`) | 22,338 |
| `jam_mapped_balanced.jsonl` | Same, capped per mood (default for `build_dataset.py`) | 8,821 |
| `build_dataset.py` | Builds `data/`: `python jam_filter.py --jam jam_queries.tsv && python build_dataset.py --artist-metadata raw.meta.tsv` (seed 42; `--artist-metadata` = MTG-Jamendo `raw.meta.tsv`, required so splits are partitioned by stable artist ID; `jam_queries.tsv` = query_id, aug_query, set columns of JAMSessions `avg_query.tsv`) | |
| `eval.py` | One command to score a model: `python eval.py --model <model>` (or `--predictions <file>`) | |

## Splits: train / val / test
| Split | Used for | Songs (artists) | Real requests from |
|---|---|---|---|
| **train** | learning (SFT, DPO) | 12,787 (1,073 artists) | JAM train queries |
| **val** | picking the best checkpoint, spotting overfitting | 2,488 (153 artists) | JAM val queries |
| **test** | final scores only, never during training | 3,211 (306 artists) | JAM test queries |

Artists are split 70 / 10 / 20 (test = the same 20% as before, so the test set did not change). Val template requests use training phrasings with the held-out openers, so no request text is identical to one in train or test. Score the validation set with `python eval.py --model <checkpoint> --data data/eval_val.jsonl`.

## How it is built
- 59 Jamendo mood tags are grouped into 14 moods (calm, happy, energetic, sad, party, romantic, dark, epic, inspiring, christmas, summer, background, kids, space). Each mood has **core tags** (clear meaning, e.g. calm: relaxing, calm, meditative, soft, mellow) and **extra tags** (fit, but vaguer, e.g. slow, dream). The builder picks moods evenly.
- **When does a song fit a request?** It needs a tag of the requested mood and **none of the tags to avoid**:
  - *mood conflicts*: e.g. calm avoids energetic, party, dark…; christmas avoids summer (so "holiday" can't mean a summer holiday); kids avoid dark, horror, sexy.
  - *situation rules* from the user's own words: studying/sleep/focus/reading/yoga → no energetic, party, action, epic, dramatic…; workout/gym/running → no calm, slow, sad…; kids/family → no dark, horror; party/dance → no sad, slow; romantic/date → no horror, dark, funny. Only the user's words are read, so "…, nothing dance" never counts as a dance situation.
  - Each example stores its `avoid_tags`, and `eval.py` uses the same rule.
- **User requests:** real user queries from JAMSessions (Melchiorre et al., RecSys 2025) first, **each used at most once per split**. A real query is only removed from the queue after its example was built; if building fails (e.g. the wished genre has too few songs for that mood), it is put back and retried up to 3 times, then logged as failed. When a mood's real queries are used up, template requests written with Claude Opus 5.5 are used instead.
  - Train: 2,130 of 3,000 requests from JAM (71.0%). Val: 216 of 300 (72.0%). Test: 234 of 300 (78.0%).
  - The share is below 80% because rare moods run out of real queries (e.g. christmas: 12 real train queries). Reusing real queries was rejected, because a few requests would dominate those moods.
- **Candidates:** always **exactly 30 different songs, never two versions of the same song** (same `dup_group`):
  - relevant: fit the mood and situation, allowed genre (avg 13.6, 9–20; grows with the playlist size)
  - traps: fit the mood but have the forbidden genre (avg 0.8, 0–4; only when the user avoids a genre)
  - distractors: another mood, drawn from the **full eligible pool** (avg 15.6, 6–21)
  - in ~25% of examples, 3–4 songs by one artist are added, so the "max 2 per artist" rule really has to be applied
  - each `eval_test.jsonl` row stores its `composition`.
- **Gold playlist (pseudo-labels):** highest score (core mood tag ×2, extra tag ×1, +2 for the wished genre), never the avoided genre, max 2 songs per artist. This is weak supervision: the gold shows what the *rules* consider relevant, not what a human listener would pick.
- **DPO "rejected":** the gold playlist corrupted one way: wrong mood, forbidden genre, duplicate, invented songs, wrong playlist size, **too many songs by one artist**. Every rejected playlist is checked: it differs from the chosen one and breaks at least one rule; otherwise another corruption is tried. Train mix: wrong mood 1,431 · wrong size 445 · invented 428 · duplicate 423 · artist limit 199 · forbidden genre 74. These negatives teach rule-following, not musical taste, so **train and evaluate SFT before DPO**.
- **Safety checks in `build_dataset.py`** (it stops with a message instead of running forever or writing bad data):
  - each mood must have enough fitting songs in each split (printed as `fitting_songs_per_mood`);
  - at most `n_examples × 20` attempts (`--max_attempts_factor`), then it stops and lists why examples failed;
  - **leakage checks** after every build, for every pair (train–val, train–test, val–test): 0 shared request texts, 0 shared real queries, 0 shared songs, 0 shared artists. A train-only build (`--splits train`) is checked against the fixed val and test sets in `--test_dir` (default `data`).

### Metadata review of gold playlists
A Claude-assisted review of 10 random test examples identified three rule errors: "calm … nothing dance" was treated as a dance situation, a calm playlist included dark/sad tags, and a Christmas playlist included a summer song tagged "holiday". The rules were updated. Some requests still mention artists or styles the keyword filter misses, including "Quentin Tarantino's soundtracks", "Flying Lotus" and "New Romantic movement". A human listening check of 50–100 playlists is still needed; tags alone cannot establish musical fit.

## Evaluation (`eval.py`): two separate groups of scores
1. **Constraints** (did it follow the rules?): `valid_json`, `exact_count`, `no_hallucination` (only candidate IDs), `no_duplicates` (incl. two versions of one song), `genre_rule_ok` (avoided genre), `artist_rule_ok` (max 2 per artist) → `constraints_ok` = all at once.
2. **Relevance** (did it pick fitting songs?): `mood_precision` (share of songs with a tag of the requested mood), `preferred_genre_precision` (share of songs with the wished genre; only the requests that name one), `gold_overlap` (agreement with the rule-based gold, **not** human-verified quality).

These are kept separate on purpose: a model can follow every rule and still pick songs of the wrong mood.

Plus a per-mood table (constraints_ok, mood precision, gold overlap).

**Reference scores on the test set:**
| Answer | constraints_ok | mood_precision | preferred_genre_precision | gold_overlap |
|---|---|---|---|---|
| Gold playlist | 100% | 100% | 65.2% (71 requests) | 100% |
| DPO "rejected" | 36.0% | 77.7% | – | 65.2% |

`mood_precision` counts a song as fitting only if it has a tag of the requested mood and none of the example's `avoid_tags`.

The gold reaches only 65.2% on preferred genre because the wish is a preference ("preferably jazz"): gold mixes genre matches with other good mood matches. Compare a model against this 65.2%, not against 100%.

## Catalogue cleaning (`build_catalogue.py`)
Rebuild: download `raw.meta.tsv`, `autotagging_moodtheme.tsv`, `autotagging_genre.tsv`, `raw_30s.tsv`, `tag_map.json` from github.com/MTG/mtg-jamendo-dataset (folder `data`), then `python build_catalogue.py --src <folder>` (optional: `pip install ftfy`).
- **Text:** 712 fields fixed: HTML codes (`&amp;` → `&`), 116 invisible zero-width characters, accents stored in two forms unified (Unicode NFC), extra/leading/trailing spaces. No real broken encoding was found; correct accents such as "BRANDÃO" or "Âme" are kept, and so are curly quotes.
- **Tags:** every mood and genre tag is checked against the official MTG-Jamendo vocabulary (0 invalid, 0 repeated). 231 songs have no genre. Jamendo's raw tags were checked as a source, but none had an official genre, so they stay `genres: []` with `genre_status: "missing"`. Nothing is guessed.
- **Duplicates:** 0 repeated track IDs. 219 groups of songs share a title and artist (ignoring case, accents and punctuation). **All are kept** and marked with `dup_group` and `dup_status`: 482 are `different_version` (different album or length), 2 are `likely_same_recording` (same album, length within 2 s). The builder never puts two songs from one group into a playlist, and `eval.py` counts them as duplicates.
- **URLs:** all 18,486 have the form `jamendo.com/track/<number>` with the number equal to the track ID (`url_ok`), and are upgraded to https. Opening every link was not possible from the build machine; spot checks of track 948 and 1376256 open the right song titles. Track 1376256's artist name shows differently on the website today (the catalogue keeps the name from the 2019 MTG-Jamendo release).

## Query cleaning (`jam_filter.py`)
- **Duplicates:** queries are compared after lowercasing and removing punctuation/extra spaces. 174 texts appeared in 2+ JAM splits; each is kept only once, in its highest-priority split (test > val > train). 632 duplicate rows removed in total, 0 cross-split duplicates left.
- **Genre labels:** only genres the query names explicitly (e.g. "bossa nova", "deep house", "hip hop"), mapped to real Jamendo genre tags; longer phrases win ("pop rock" → `poprock`, not `pop`). If no genre is named, the label is **`unspecified`**: nothing is guessed. Result: 6,326 queries with a genre, 16,012 `unspecified`.
- **Mood balance:** in the full file, calm is 41.8% and energetic 27.4%. `jam_mapped_balanced.jsonl` caps each mood at 1,200 train / 150 val / 150 test queries (calm → 17.0%). Rare moods are kept whole and not duplicated or invented.

## Split overlap
- The original name-based partition has 0 shared songs, but train and test share one artist identity under different casing. The prepared training variant excludes that identity using official artist IDs; see the audit.
- JAM queries follow JAM's own train / val / test split after cross-split de-duplication → **0 requests** shared between any two splits.
- Each split has its own random generator, so the **val and test sets are byte-for-byte identical** for every train variant.
- `build_dataset.py` checks exact display names and request text. The separate validator additionally checks canonical names, stable artist IDs and request embeddings; exact-string checks alone do not prove semantic separation.

## Licence
Song metadata from MTG-Jamendo is CC BY-NC-SA 4.0; JAMSessions queries (Zenodo record 15968495) are CC BY-SA 4.0. Their attribution/share-alike and redistribution terms need review together; a combined noncommercial label alone does not resolve compatibility. **Competition training and release remain blocked pending written clarification from Jamendo and the organizers**, including the rights required by the Halo Competition Terms. See the [license review](jamendo_validation.md#licensing-and-competition-blockers).

## Models that generated data (needed for the submission)
- JAM queries were expanded by the JAM authors with **DeepSeek-R1-Distill-Qwen-7B** (from real search queries + playlist titles).
- Template request phrasings were written with **Claude Opus 5.5** (Anthropic, Claude app).

## Recommended order of work
0. ✅ Data built and checked automatically; ⬜ human check of 50 gold playlists (split across the team).
1. **Baseline:** score the base model on `data/eval_test.jsonl` (the "before" numbers).
2. **SFT:** train on `data/sft_train.jsonl`, save checkpoints.
3. **Validation:** score each checkpoint on `data/eval_val.jsonl` and keep the best one. Never use the test set for this.
4. **Final evaluation:** score the chosen checkpoint once on `data/eval_test.jsonl` and compare with the baseline.
5. Optional: second SFT run with another seed; `data/` vs `data_full/` comparison.
6. Optional **DPO** on `data/dpo_train.jsonl` (check with `dpo_val`), then score it on the **same** test set and compare base vs SFT vs SFT+DPO.

## Known limits
- **Genre:** 72.5% of `jam_mapped_balanced.jsonl` is `unspecified`, because most users don't name a genre. That is the correct label, not missing data. Genre is a secondary signal; mood is the main one.
- **Balanced vs. full queries:** the balanced file keeps 8,821 of 22,338 queries; the full file is unchanged and can be used with `--jam_train jam_mapped.jsonl --out data_full --splits train`.
- **Rare moods:** christmas, background, space and dark have few real queries, so they are mostly template requests. Read their per-mood scores as rough signals.
- **Pseudo-labels:** gold playlists come from tag rules, not human preference.
- **Metadata only:** no audio, so no judgement of sound, tempo or transitions.
- **Mood mapping** is keyword-based, so a few requests land in a slightly wrong mood, and some real queries still name artists or styles the filter missed.
- **Mood/situation rules** are hand-written keyword lists; they remove obvious mismatches but can't judge how a song sounds.
