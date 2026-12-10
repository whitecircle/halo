# HALO DJ

A personalized playlist model built with Qwen3-4B and Halo. The goal is to turn short music requests into playlists that match the listener's mood, activity and preferences.

The repository includes dataset preparation scripts, a music catalogue pipeline, training configs and evaluation tools. Model training has not started yet.

## Project structure

- `data/` — raw, processed, synthetic and evaluation datasets
- `scripts/` — data collection, cleaning and dataset generation
- `configs/` — training configurations
- `training/` — checkpoint selection
- `evaluation/` — playlist generation and scoring
- `tests/` — pipeline tests
- `docs/` — dataset details and run instructions

Large datasets and model files are kept out of Git.

## Documentation

- [Data sources and licenses](docs/data_sources.md)
- [Jamendo dataset](docs/jamendo_dataset.md)
- [Jamendo validation and training blockers](docs/jamendo_validation.md)
- [Training and evaluation](docs/training.md)
