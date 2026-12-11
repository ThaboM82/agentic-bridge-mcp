# Prompt changelog

One row per prompt change. Bump the version in the prompt module, run the eval
gate, then add the new version, hash and score here. A test fails if a
registered version or hash is missing from this file.

| Date | Prompt | Version | Hash | Change | Eval score |
|---|---|---|---|---|---|
| 2026-12-09 | workflow_review | v1 | 28ac1f80a0ff | Added registry entry, prompt hash, Unicode normalization and a narrower role-hijack pattern | 1.000 (dry-run golden set) |