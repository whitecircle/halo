# HALO DJ

A personalized playlist model built with Qwen3-4B and Halo. The goal is to turn short music requests into playlists that match the listener's mood, activity and preferences.

The repository includes dataset preparation scripts, a music catalogue pipeline, training configs and evaluation tools. SFT, DPO and offline GRPO have been trained; see [Results](docs/results.md). Model: [gorovuha/halo-dj-qwen3-4b](https://huggingface.co/gorovuha/halo-dj-qwen3-4b). Dataset: [gorovuha/halo-dj-jamendo-6k](https://huggingface.co/datasets/gorovuha/halo-dj-jamendo-6k). Write-up: [HALO DJ](https://huggingface.co/spaces/gorovuha/halo-dj).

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

- [Data (write-up version)](docs/data.md)
- [Data sources and licenses](docs/data_sources.md)
- [Jamendo dataset](docs/jamendo_dataset.md)
- [Jamendo validation (first build)](docs/jamendo_validation.md)
- [Training and evaluation](docs/training.md)
- [Results](docs/results.md)
- [General-capability check (IFEval, MMLU, GSM8K, tool use)](docs/general_check.md)
