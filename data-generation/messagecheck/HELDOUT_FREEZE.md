# MessageCheck held-out evaluation freeze

- Frozen file: `data-generation/messagecheck/heldout_cases.json`
- SHA-256: `8846064d555f510bf78f53a4217a76d22b5551cf852ec2cc825e7d871e2c9d8a`
- Frozen on: 2026-12-10, before any model output on these cases was seen and before any training data was generated.
- Authoring: every case in the file is hand-authored (see each case's `source_note`), modeled on publicly published consumer-protection guidance about impersonation, phishing, and fraud. No model generated any held-out case text.
- Structure: 36 cases, three groups of 12 (`impersonation`, `legitimate_urgent`, `unclear`), 36 distinct topic families (one per case).
- Dev split: `dev_cases.json` (16 cases, 16 disjoint topic families) is the only set used for iteration. `validate_cases.py` refuses a dev set whose topics overlap the held-out topics or whose messages are near-duplicates of a held-out message.

From this commit on, the held-out file's topics and cases are untouchable. Any change to the frozen file breaks the recorded SHA-256 above and invalidates the evaluation. The validator, the authoring spec (`README.md`), and the scorer live beside it so judges can author fresh cases for the frozen topic families, verify them, and freeze them the same way.
