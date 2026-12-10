# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-10

### Added
- Torch-free detectors with versioned scheme IDs:
  `vllm/gumbel/philox4x32-10-v1`, `vllm/dual_key_gumbel/philox4x32-10-v1`,
  `sglang/gumbel/murmur3-x86_32-v1` (single and dual key).
- Golden vectors: vLLM's own detection goldens (23 cases) and Philox
  compatibility vector reproduce within vLLM's 1e-9 tolerance; SGLang hash
  contract vectors cross-checked against the `mmh3` MurmurHash3 implementation.
- Versioned JSON keyring with key files / environment variables, key rotation
  and retirement (retired keys are still tested).
- Multi-tokenizer routing via the `tokenizers` package.
- Holm and Bonferroni correction across candidate configurations (log-space,
  no underflow).
- `calibrate`: empirical false-positive rates per key and family-wise on a
  benign corpus, with Wilson 95 % upper bounds.
- FastAPI server with a public tier (verdict + evidence basis) and an expert
  tier (per-candidate scores) behind hashed bearer tokens.
- CLI: `schemes`, `detect`, `detect-raw`, `keyring`, `calibrate`, `token`, `serve`.
- Reference generators (`wmverify.simulate`) for positive controls.
