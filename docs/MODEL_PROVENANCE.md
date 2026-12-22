# Model and artifact provenance

Baseline [1f734be8ac8fc981f84c6beb9c5f981d4dfec553](https://github.com/hackerlearnone-netizen/OpenAerialAI/commit/1f734be8ac8fc981f84c6beb9c5f981d4dfec553), review 2026-12-22.

The source repository publishes software and aggregate research reports, not the original model files or data. [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES.md) records observed source versions and gaps. The prior research model card and dated experiment reports are retained as historical documentation.

## Existing evidence
- All 16 result files are included in the baseline file manifest. 105 reported hash occurrences (62 distinct values) were copied from model/checkpoint-specific fields in six existing JSON reports. See [checkpoint manifest](../manifests/checkpoints.json). Repeated report fields or base weights are not separate trained models.
- Values come from the reports only; no actual file was downloaded or rehashed. Dataset, prediction and other unrelated digests are not treated as checkpoint hashes.
- Reports without explicit checkpoint identifiers remain unverified. A summary is not the raw run log, model binary or a full chain of title.

## Private ledger — to fill during authorized archival work
For each artifact use: immutable ID, filename, byte size, SHA-256 of actual bytes, storage location (private), source commit and exact environment, run identifier and date with timezone, parent/base model ID/revision/hash, data release and terms, contributor/holder evidence, source notices, actual approval record, intended scope, status and independent verification date. Preserve original run logs, manifests, metrics and receipts. Record discrepancies without rewriting historic claims.

Do not publish private paths, data, or weights merely to complete a ledger. Do not run new jobs to create retrospective evidence. Rehash existing artifacts offline when the owner has access and retain timestamped evidence. No further use, redistribution or licensing of uncleared artifacts is granted by this inventory.
