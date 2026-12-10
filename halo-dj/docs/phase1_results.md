# Phase 1 pilot results — 2026-12-09

Official CPCD snapshot: `db633b012aa9607598cd635db9e7f7623e812767`.
No training, inference, synthetic generation, publication, commit or push was performed.

| Split | Conversations | Turns | Unique track IDs | Unique artists | Positive song labels | Negative song labels |
|---|---:|---:|---:|---:|---:|---:|
| dev | 450 | 2,416 | 63,243 | 30,065 | 8,473 | 2,400 |
| train (dev subset) | 400 | 2,129 | 57,061 | 27,199 | 7,468 | 2,133 |
| val (dev subset) | 50 | 287 | 8,850 | 5,168 | 1,005 | 267 |
| test | 467 | 2,448 | 60,235 | 27,928 | 8,505 | 2,319 |

No repeated conversation IDs or identical conversation records were found within each split. Empty lists in the inspection report mean no entries, not necessarily missing annotation. Dev has two empty release-title values; titles and artist lists were present.

The pilot contains the first 50 dev track IDs in lexical order, 61 distinct normalized artist names, and no repeated IDs or normalized title/artist combinations. This deterministic sample is not representative of the full catalogue.

MusicBrainz: 7 accepted matches (14%), 28 unmatched, 12 ambiguous and 3 requiring review. Initial transient failures were retried; the final checkpoint has 50 rows and no error status. Accepted means the conservative string-matching rule passed, not human verification. Duration and recording first-release year are available for the seven accepted records.

AcousticBrainz: 3 available (6% of the pilot; 3/7 accepted MBIDs), 4 accepted MBIDs absent, 43 without accepted MBID. All 50 tracks have an explicit collection status. BPM/danceability coverage is 6%. High-level predictions are retained separately; unified mood/genre arrays are not inferred from them. Energy, explicit and language remain unknown. Both JSONL and Parquet contain 50 catalogue records.

Contamination audit: official dev/test share 51 normalized individual user requests, 13,838 track IDs and 14,326 canonical clusters; train/val share 8 normalized requests and 2,820 clusters. No shared conversation IDs or >=0.8 word-trigram conversation pairs were found. Short boilerplate requests can explain some equality, but this needs manual review. These are potential overlaps, not proof of duplicate full examples. Semantic near duplicates remain untested. Original splits remain intact; publication is gated.

Seven unit tests pass, covering Unicode/version preservation, extraction labels/splits, ambiguity/wrong artists, null metadata, contamination, cached HTTP/UTF-8 IO and resume persistence. Live collection, cached reruns and Parquet export were exercised on Windows with Python 3.14.4 and PyArrow 23.0.1. Linux commands are documented but were not executed here.

Recommendation: review all seven accepted matches and fifteen ambiguous/review cases before scaling. Improve retrieval only after reviewing failures; do not lower acceptance thresholds merely to improve coverage. Next use a seeded representative dev sample. AcousticBrainz is accessible but sparse; avoid full archives at this stage. CPCD supplies genuine human feedback and should remain the primary preference source. Jamendo requires competition-license clarification; ListenBrainz would add implicit listens, not explicit preference pairs.

Full local evidence: `reports/cpcd_inspection.json`, `reports/validation_dev.json`, raw cache files, and `data/raw/cpcd/manifest.json`. These large/local artifacts are ignored by Git.
