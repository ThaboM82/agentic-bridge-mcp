# Evaluation policy

- Golden dataset: `evals/datasets/golden.jsonl`, grown from real failures.
- Gate: `python -m app.evals.runner` must score at least 0.9 in CI.
- Replace the dry-run target with the real workflow via `--target`.
- Review failing cases before every release.