# Trajectories

Session logs of the coding agents that built this entry (track ft-inkling, Phish In The .Net), for the HALO trajectories requirement. The manifest lists the archive path or its Hugging Face address once packaged.

## What goes here

Raw session export files (JSONL, JSON, or Markdown) dropped by the harness or the team lead. Do not edit them by hand; `prepare_trajectories.sh` does the redaction and packaging.

## Process

1. Drop session files into this directory.
2. From the repository root run:

   ```bash
   bash trajectories/prepare_trajectories.sh
   ```

   The script scans with trufflehog (docker image, no install, per AGENTS.md), applies the standing redaction patterns below, fails if trufflehog still finds a live secret, then writes `trajectories.tar.gz` next to this README.

3. If `trajectories.tar.gz` is under 10 MB, commit it and list the path in the manifest `trajectories` field; otherwise upload it to a public Hugging Face repository and list its https://huggingface.co/ address.

## Standing redaction rules

- OpenRouter keys (`sk-or-v1-...`), any `sk-` style API keys, Bearer tokens, `hf_` Hugging Face tokens, and OAuth tokens are replaced with `REDACTED` regardless of trufflehog findings. Public commit hashes are false positives and stay.
- Only sessions used for this submission are included; no unrelated sessions.
