# Matching review and next collection sample

The 50-track pilot was collected with policy 2. The 500-track seeded sample (`dev_500_seed42`) has now been collected with policy 3: 157 matched, 148 review, 16 ambiguous, 161 unmatched and 18 errors. AcousticBrainz features are available for 105 tracks (21%). The validation report has no invalid records or duplicate track IDs; publication and overlap review remain open. Rerun the collectors to retry errors before increasing the sample.

## Review the 50-track pilot

Export the stored candidates without making network requests:

```powershell
python -m scripts.collection.review_matches --data-dir data/processed/dev --output-dir reports/musicbrainz_review_50
```

Open `reports/musicbrainz_review_50/candidates.csv`. Start with rows where `previously_selected` is true, then inspect the ambiguous/review tracks. All 50 tracks are included, including unmatched tracks with no candidates. For each candidate:

- Compare the full title and artist credit. Check collaborations and alternate artist spellings.
- Compare the CPCD album with the candidate's releases.
- Check for live, demo, karaoke, remix, instrumental and other version differences.
- Follow the recording link when metadata alone is insufficient.
- Enter `accept`, `reject` or `unsure` in `decision`, with the reason in `notes`. Accept at most one MBID per source track.

Leave uncertain cases unresolved. Matching title/artist alone does not establish that two records refer to the same recording. Source video IDs are identifiers; this workflow does not download audio.

The CSV is for review only. Editing it does not change matches or the catalogue. Review decisions will need a separate validated import before they can override collection results. Existing review files are never overwritten; choose another output directory for another export.

Legacy pilot results do not record whether all search candidates were returned. Their policy suggestions remain conservative until retrieval completeness is known. The original 7 accepted matches are historical results from the earlier policy, not newly verified matches.

## Check the changes

```powershell
python -m unittest discover -s tests -v
```

New cases cover album disambiguation, recording versions, incomplete searches, artist credits, input-sensitive resume, offline review, seeded sampling and stale acoustic metadata.

## Prepare 500 development tracks

Use a new directory so the original pilot remains intact:

```powershell
python -m scripts.collection.extract_tracks --split dev --limit 500 --sampling random --seed 42 --output-dir data/processed/dev_500_seed42
```

Sampling orders unique CPCD track IDs by SHA-256 of `seed:track_id` and selects the first 500. It is reproducible and avoids the original lexical-prefix sample, but is not stratified by genre, language or popularity. Different IDs may still represent the same recording. The manifest records the seed, selected IDs, population size and available source snapshot checksums. Preferences are extracted for the full selected split, not just these 500 tracks.

Development includes the official train/validation subsets. Do not combine these as independent datasets or treat the whole development sample as a final training set. Official test data is not used in sampling.

## Enrich after the pilot review

The following commands make external API requests when you run them:

```powershell
python -m scripts.collection.collect_musicbrainz --split dev --data-dir data/processed/dev_500_seed42
python -m scripts.collection.collect_acousticbrainz --split dev --data-dir data/processed/dev_500_seed42
python -m scripts.preprocessing.merge_datasets --split dev --data-dir data/processed/dev_500_seed42 --parquet
python -m scripts.preprocessing.validate_data --split dev --data-dir data/processed/dev_500_seed42 --report reports/validation_dev_500_seed42.json
```

Run one collector at a time. MusicBrainz uses the existing 1.1-second request interval, retries and raw response cache. Strict searches use the full title plus every artist, with an additional album-constrained search first when an album is available. At most 25 candidates are requested per query. Truncated searches or failed requests are never treated as confident matches.

Only when the strict searches return no recordings, fallback searches are tried in order until one returns something: the title without bracketed annotations (`(From …)`, `[Karaoke Version]`) with every artist, then, for multi-artist tracks, the full and the shortened title with the first artist. Fallbacks only widen retrieval; their candidates go through the same acceptance rule, so most of them land in `review` rather than `matched`. Each row records `search_stage` (`strict` or `fallback`).

Policy 3 requires exact normalized title and full artist credit, matching version indicators, and an album release when CPCD provides one. The album may differ only by a trailing edition qualifier (Deluxe, Expanded, Edition, Remaster, Anniversary, Bonus, Special, Legacy, Reissue, Collector); `(… Version)` alone is not an edition, because it can name a re-recording. The top candidate needs a score margin of at least 0.08 over the next one, with one exception: when every candidate within the margin passes all checks and their durations are all known and within 3 seconds, they are treated as duplicate MusicBrainz entries for one recording. The entry on the most releases is accepted and the others are listed in `equivalent_mbids`. Confidence remains a similarity score, not a probability.

Re-scoring the stored policy-2 candidates of `dev_500_seed42` offline (without fallback searches) moves 28 ambiguous and 7 review tracks to matched (118 → 153). Fallback searches need network and are not included in that estimate.

Resume checks both policy version and source metadata fingerprint. Earlier decisions are reconsidered when either changes; raw cache responses can still be reused, so a policy rerun mainly costs requests for fallback searches. Both collectors append one line per track and compact the file once at the end. An interrupted run leaves an uncompacted file that may repeat track IDs; rerunning the same command finishes and compacts it, and should be done before merging. AcousticBrainz rows are reused only for the same accepted MBID; errors are retried. Acoustic features are merged only when their MBID matches the accepted recording. Missing values stay null.

Compare accepted, ambiguous, unmatched and error counts, inspect a sample of accepted matches, and check acoustic coverage before increasing collection again. License clearance and exact/near-duplicate review remain required before publication.
