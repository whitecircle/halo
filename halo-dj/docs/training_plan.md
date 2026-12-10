# Training plan

Use `docs/training.md` for commands and paths.

1. Verify dataset licenses and the current competition requirements.
2. Use the audited 2,326-row training variant and fresh train-format evaluation metadata; see [validation results](jamendo_validation.md). Original files remain preserved.
3. Run a small GPU evaluation and a five-step SFT smoke test in the Halo environment.
4. Train SFT and select the checkpoint using validation scores.
5. Compare DPO and offline GRPO from the selected SFT checkpoint if compute allows.
6. Measure general instruction-following and math performance alongside playlist metrics.
7. Run the final test protocol with the same settings for base and tuned models.

Keep the original artist partition fixed when generating fresh evaluation examples. Changing the builder seed changes the partition; it does not create an independent test set.

Track constraints, mood relevance, preferred genre, gold overlap and output length separately. Gold overlap measures agreement with tag rules, not human musical preference.

The audit reconstructed fresh train evaluation rows without loading the stale file, checked token lengths and filtered the shared artist and high-similarity requests. Before training, verify the prepared data in the official Halo image and obtain competition-license clarification. Before release, complete human quality review and dataset cards. Dataset-generation model attribution is in `docs/jamendo_dataset.md`. Public release requires license clearance for MTG-Jamendo and JAMSessions.

GPU validation, a fresh-item generator and general-performance benchmarks are still pending.
