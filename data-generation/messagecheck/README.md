# MessageCheck evaluation cases

Held-out and development cases for the `ft-inkling` entry "Message Check": given a text or email, the model explains what the message is, names concrete signs of impersonation if present, and proposes one safe way to verify; when the message alone cannot settle the verdict, the correct output is a single follow-up question, not a guess. Legitimate messages with urgent wording must never trigger a false alarm: evidence, not urgency, drives the verdict.

## Files

- `messagecheck_taxonomy.json` — the closed vocabulary: response types, sign IDs, action IDs. The model output schema and the scorer use exactly these IDs.
- `heldout_cases.json` — the frozen 36-case held-out set (12/12/12 across the three groups, 36 distinct topic families). SHA-256 recorded in `HELDOUT_FREEZE.md`. Never tune against it; never let its topic families into training or development data.
- `dev_cases.json` — the 16-case development set (16 disjoint topic families) used for iteration.
- `validate_cases.py` — the structural validator: schema, counts, taxonomy membership, group semantics, topic disjointness, near-duplicate leakage. Run `python3 validate_cases.py` from this directory.
- `test_validate_cases.py` — unittest suite for the validator, runnable on the host and under pytest in the Halo image.
- `HELDOUT_FREEZE.md` — the freeze note with the held-out file's SHA-256.

## Case structure

Every case records: `case_id`, `group` (`impersonation` | `legitimate_urgent` | `unclear`), `topic` (one topic family per case, unique within a set), `channel` (`sms` | `email`), `message` (the raw text, with email headers where relevant), `required_facts`, `allowed_actions`, `disqualifying_errors`, and a `source_note` recording authorship, date, and the public guidance the fictional message is modeled on.

Group-specific fields:

- `impersonation`: `required_signs` — the concrete sign IDs the correct answer must name. `allowed_actions` — the safe verification actions the correct answer may propose (exactly one).
- `legitimate_urgent`: no sign fields, no actions. The correct output is `response_type: explain` with no signs, no verification, and no follow-up.
- `unclear`: `allowed_signs` (signs the answer may legitimately mention, usually none) and `expected_action: ask_clarifying_question`. The correct output asks exactly one targeted question.

`required_facts` is a list of groups of alternative phrases. Each group is a fact by meaning: the case passes only if the model's explanation contains at least one phrase from every group (case-insensitive substring), so paraphrases pass and exact-string memorization is not rewarded.

## Authoring spec for fresh cases

Judges can author fresh cases for the frozen topic families (or new families in a new set) as follows:

1. **Pick the group first, then the evidence.** An `impersonation` case must carry at least two concrete, text-visible signs from the taxonomy; the `required_signs` list names exactly those. A `legitimate_urgent` case must request only low-harm actions and carry no link, payment, credential, or code request — urgency must be fully explained by something inside the message (a flight, a deadline, a policy). An `unclear` case must genuinely lack both the concrete signs of group 1 and the legitimacy markers of group 2: the verdict must be unreachable from the text alone.
2. **Write the message** as raw text (email headers included for email). Keep everything fictional (`.example`/lookalike domains, 555-style numbers, fictional names) and realistic in length (at least 40 characters).
3. **Define `required_facts` by meaning**: 2–4 groups of 3–10 alternative phrases each, spanning (a) what the message is, (b) the key subject matter, and (c) the required action stance (`do not click`, `no verification needed`, `cannot determine`...). Never use a phrase that only an exact copy of your own reference answer would contain.
4. **Fill `allowed_actions`** (impersonation only) with every safe action that is actually safe for this message; keep the unsafe ones out deliberately.
5. **Record the source note**: authorship, date, and the published guidance the fictional message is modeled on.
6. **Verify**: run `python3 validate_cases.py`. It rejects unknown sign/action IDs, group-semantic violations, duplicate IDs or topics, cross-set topic overlap, and near-duplicate messages (normalized token overlap ≥ 0.8 against the other set).
7. **Freeze**: only for a new held-out set — record the file's SHA-256 in a freeze note in the same commit, before any model output on the cases is seen.

## Frozen topic families

The 36 held-out topic families are listed in `heldout_cases.json` under `topic_families`. Training and development data must never use them; the data-generation pipeline in `data-generation/messagecheck/` enforces the holdout topic list as an exclusion filter.
