# Contributing

Thanks for helping. Small, focused pull requests are easiest to review.

## Development setup

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

## Rules for scheme changes

- Every detector must reproduce the engine's own published vectors where they
  exist. Do not loosen a golden tolerance to make a test pass.
- If an engine changes its PRF input mapping or statistic, add a **new** scheme
  ID (for example `-v2`) and keep the old one so previously marked text stays
  detectable.
- Cite the upstream source file or document (with commit) for every constant.
- Never commit real watermark keys. Test keys in fixtures are fine.

## Regenerating vectors

`scripts/make_vectors.py <path to vllm tests/watermarking/watermarking_goldens.json>`
rewrites `tests/vectors/`. Explain any diff in the pull request.
