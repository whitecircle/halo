#!/bin/sh
# Package the agent session logs in trajectories/ for the HALO submission.
# Usage: bash trajectories/prepare_trajectories.sh   (from the repository root)
set -eu

DIR="trajectories"
OUT="trajectories.tar.gz"

if [ ! -d "$DIR" ]; then
  echo "error: $DIR/ does not exist" >&2
  exit 1
fi

if [ -z "$(ls "$DIR" | grep -v -e '^README.md$' -e '^prepare_trajectories.sh$')" ]; then
  echo "error: no session files in $DIR/ yet (only README and script found)" >&2
  exit 1
fi

# 1. Standing redaction: OpenRouter keys, generic sk- API keys, Bearer and HF tokens.
#    Public commit hashes are false positives and stay.
find "$DIR" -type f ! -name 'README.md' ! -name 'prepare_trajectories.sh' -print0 |
  xargs -0 sed -i \
    -e 's/sk-or-v1-[A-Za-z0-9]\{8,\}/REDACTED/g' \
    -e 's/sk-[A-Za-z0-9]\{20,\}/REDACTED/g' \
    -e 's/hf_[A-Za-z0-9]\{20,\}/REDACTED/g' \
    -e 's/Bearer [A-Za-z0-9._-]\{20,\}/Bearer REDACTED/g'

# 2. Secret scan (no install needed; per AGENTS.md).
if command -v docker >/dev/null 2>&1; then
  docker run --rm -v "$PWD:/pwd" trufflesecurity/trufflehog:latest filesystem /pwd/"$DIR" ||
    { echo "error: trufflehog found a live secret; redact it and rerun" >&2; exit 1; }
else
  echo "warning: docker not available; trufflehog scan skipped, redaction patterns applied only" >&2
fi

# 3. Compress.
tar -czf "$OUT" "$DIR"
SIZE=$(wc -c < "$OUT")
echo "wrote $OUT ($SIZE bytes)"
if [ "$SIZE" -lt 10485760 ]; then
  echo "under 10 MB: commit $OUT and list the path in the manifest trajectories field"
else
  echo "over 10 MB: upload $OUT to a public Hugging Face repository and list its address"
fi
