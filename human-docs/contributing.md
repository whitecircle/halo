# Contributing

This is the short version. The full policy is in the root
[`CONTRIBUTING.md`](../CONTRIBUTING.md).

Bug reports, proposals and focused pull requests are welcome. If you want to make a code change, you
need an accepted issue and a maintainer's `/approve @your-handle` on it before you open a PR. PRs
from unapproved contributors are closed automatically. See the full policy for the issue templates,
the gate and working from a fork. Report security issues privately
([`SECURITY.md`](../SECURITY.md)).

## Own your code

Halo itself is built with AI, and the images ship [skills](ai-tooling.md) that teach an agent how to
work in this codebase. You are welcome to use AI to write code too, but you must understand and own
every line of it. Don't submit code you can't explain. The PR template asks you to disclose the
scaffold and models you used.

## Checklist

1. You need an accepted and approved issue first. Then open a PR that is focused, and keep the diff
   under about 2,000 lines.
2. Pull or build the image, and run the following gates:

   ```bash
   make lint && make format   # host
   make docs                  # host (stdlib Python 3.12+): links, anchors and code references
   make seed-hf-cache         # image: Hub configs and tokenizers the CPU tests read
   make test-cpu              # image, no GPU needed
   make test-gpu-core         # image, for GPU-affecting changes
   ```

   Re-run `make seed-hf-cache` when you add a Hub repo to `tests/common/models.py` or `examples/`.
   Hosted CI only runs lint, the convention tests and the docs checks, so report your test results
   in the PR. If you change a path in `.github/sensitive-paths`, you also need a maintainer to add
   the `sensitive` label.
3. Write tests that fail when the behavior breaks. Smoke-only tests and `assert x is not None` are
   not enough. See the test guide in
   [`agent-docs/contributing/`](../agent-docs/contributing/README.md) ↗.
4. Sign every commit (SSH or GPG), including when working from a fork. PRs are squash-merged, and
   GitHub won't merge one while any commit lacks a verified signature. See
   [`CONTRIBUTING.md`](../CONTRIBUTING.md) for setup and re-signing.
5. Never commit secrets, `.env` or keys.

See the [contributor guide](../agent-docs/contributing/README.md) ↗ for building the image, the test
tiers and the docs tooling, and
[Development environment](../agent-docs/contributing/development-environment.md) ↗ for IDE and
dev-container setup.
