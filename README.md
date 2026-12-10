# wmverify

[![CI](https://github.com/Xeltic69/wmverify/actions/workflows/ci.yml/badge.svg)](https://github.com/Xeltic69/wmverify/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Xeltic69/wmverify?sort=semver)](https://github.com/Xeltic69/wmverify/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Language](https://img.shields.io/github/languages/top/Xeltic69/wmverify)
[![Last commit](https://img.shields.io/github/last-commit/Xeltic69/wmverify)](https://github.com/Xeltic69/wmverify/commits/main)

A self-hosted detection service and Python library for **engine-native LLM text
watermarks**: the vLLM Gumbel/Philox scheme and the SGLang Gumbel/MurmurHash3
scheme. It needs neither vLLM nor torch, only `numpy` and `tokenizers`. It
keeps a **versioned keyring** of every configuration a deployment has served,
with key rotation and retired keys that are still tested. It sends text through
the right **tokenizer** for each key, corrects for testing many candidates
(**Holm or Bonferroni**), and measures the **false-positive rate** on your own
benign traffic. It serves an **HTTP API** with a public tier (verdict only) and
a verified-expert tier (scores). Every result states its evidence basis.

**Status: alpha (v0.1.0).** The detectors reproduce vLLM's own golden vectors.
The service layer is new and has not been used in production.

## Why this exists, and what exists already

Since 2026, vLLM and SGLang can watermark generated text while sampling. Each
engine ships *detector primitives*. Neither ships a detection *service* that a
deployer can run for years across keys, tokenizers and engine versions:

| Project | What it gives you | What is missing for a deployer |
|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) `vllm/v1/watermarking/` | Gumbel and dual-key Gumbel with the Philox PRF; torch detectors; a minimal [reference server](https://github.com/vllm-project/vllm/blob/main/examples/basic/online_serving/watermark_detection_server.py) with one key and one tokenizer | The [docs](https://github.com/vllm-project/vllm/blob/main/docs/features/watermarking.md) tell you to keep every served config, test against each with a multiple-testing correction, and measure FPR with the deployed key. You have to build that yourself. In [RFC #53916](https://github.com/vllm-project/vllm/issues/53916), a user who needs historical keys, several tokenizers and several vLLM versions agreed with the maintainers that a standalone detection service is the better approach |
| [SGLang](https://github.com/sgl-project/sglang) `srt/sampling/watermarking/` | Its own Gumbel scheme with an [incompatible MurmurHash3 hash contract](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/text_watermarking.mdx); a pure-Python detector; a [reference detection server](https://github.com/sgl-project/sglang/tree/main/examples/watermark) | One configuration per server, and SGLang's docs tell you to protect that reference endpoint |
| [google-deepmind/synthid-text](https://github.com/google-deepmind/synthid-text) (1.3k stars) | SynthID-Text reference | SynthID only |
| [THU-BPM/MarkLLM](https://github.com/THU-BPM/MarkLLM) (1.1k stars) | Research toolkit covering many algorithms | Uses its own hashing, so it is not bit-compatible with what the engines emit |

wmverify is the missing layer: it is vendor-neutral, its detectors are
bit-compatible with what the engines emit, and it adds keyring, routing,
statistics, calibration and access control.

## Install (from GitHub)

```bash
pip install "git+https://github.com/Xeltic69/wmverify"            # library + CLI
pip install "wmverify[server] @ git+https://github.com/Xeltic69/wmverify"  # + HTTP API
```

Python >= 3.10. Not published on PyPI.

## Quickstart (CLI)

```bash
wmverify keyring init ring.json
wmverify keyring add-tokenizer ring.json qwen3 --pretrained Qwen/Qwen3-8B   # or --file tokenizer.json
wmverify keyring add ring.json --id prod-2026a --scheme vllm/gumbel/philox4x32-10-v1 \
    --tokenizer qwen3 --key-file /run/secrets/wm_key --param context_width=4
wmverify detect --keyring ring.json --file suspicious.txt          # add --json for the full report
```

The exit code is 0 for `watermark_detected`, 1 for `no_watermark_detected`,
2 for `inconclusive` and 3 for errors. A full walkthrough covering rotation,
calibration, tokens and the server is in
[`examples/cli_walkthrough.sh`](examples/cli_walkthrough.sh). Run `wmverify <command> --help` for the options.

Without a keyring, for one scheme and key:

```bash
wmverify detect-raw --scheme sglang/gumbel/murmur3-x86_32-v1 --key 0123456789abcdef \
    --param context_window=4 --token-ids "[151644, 872, 198, ...]"
```

## Library

```python
from wmverify import Keyring, Verifier, create_detector

# a single detector on token IDs
det = create_detector("vllm/dual_key_gumbel/philox4x32-10-v1", "42", {"alpha": 0.1})
print(det.detect(token_ids).p_value)

# every candidate in a keyring, with tokenizer routing and Holm correction
report = Verifier(Keyring.load("ring.json")).verify(text=text, alpha=0.01, correction="holm")
print(report.verdict, report.to_dict("public"))
```

See [`examples/library_quickstart.py`](examples/library_quickstart.py).

## HTTP API

```bash
wmverify token new --tokens-file tokens.json --name factcheck-desk --tier expert   # prints the token once
wmverify serve --keyring ring.json --tokens-file tokens.json --calibration calibration.json
curl -s localhost:8000/v1/detect -H 'content-type: application/json' -d '{"text": "..."}'
curl -s localhost:8000/v1/detect -H "authorization: Bearer $TOKEN" -d '{"text": "..."}' -H 'content-type: application/json'
```

| Endpoint | Public tier | Expert tier |
|---|---|---|
| `POST /v1/detect` (`text`, or `token_ids` + `tokenizer`; optional `prompt_token_ids`) | verdict, evidence basis (`watermark`), engine and scheme of the match, method, limitations | plus per-candidate scores, p-values, adjusted p-values, key metadata (never key material) and calibration |
| `GET /v1/schemes` | scheme and tokenizer names, candidate count | plus key metadata |
| `GET /healthz` | status | status |

Tokens are stored only as SHA-256 hashes. `--no-anonymous` makes even the
public tier require a token. Why have tiers: vLLM's docs warn that scores and
p-values reveal the per-token signal, and that repeated queries can use them to
imitate or remove a watermark.

## Supported schemes

| Scheme ID | Source of truth (pinned) | Parameters |
|---|---|---|
| `vllm/gumbel/philox4x32-10-v1` | vLLM [`prfs/philox.py`, `gumbel.py`, `detector.py`](https://github.com/vllm-project/vllm/tree/31ee9563f47de4586b86bfc47be879b5d165ebd7/vllm/v1/watermarking) | `context_width` (4), `deduplicate_contexts` (true) |
| `vllm/dual_key_gumbel/philox4x32-10-v1` | same; keys derived with SHA-256 as in `config/watermarking.py` | + `alpha` (0.1) |
| `sglang/gumbel/murmur3-x86_32-v1` | SGLang [hash contract and detection rules](https://github.com/sgl-project/sglang/blob/9562cf59e1fca4f5ae4ebddbc2063cf1a023ffb8/docs/docs/advanced_features/text_watermarking.mdx) | `context_window` (4), `mixing_probability` (0.5), `max_contexts` (4096); `key_b` for dual key |

Keys use each engine's own notation: vLLM keys are decimal integers below
2^64, and SGLang keys are 1 to 16 hex digits. Scheme IDs are versioned. If an
engine changes its PRF input mapping, a `-v2` ID is added and `-v1` stays, so
text marked earlier can still be detected.

## Keyring

The keyring is a JSON file (`wmverify-keyring/1`, see
[`examples/keyring.example.json`](examples/keyring.example.json)). Each entry
has an `id`, a `scheme`, `params`, and a `tokenizer` name. Key material comes
from `key_file` or `key_env` (or an inline `key` for tests); SGLang dual key
adds `key_b_file`, `key_b_env` or `key_b`. Each entry also carries a `status`
(`active` or `retired`), `valid_from` and `retired_at`.
`wmverify keyring rotate` retires a key and adds its successor with the same
scheme, parameters and tokenizer. By default, retired keys are still tested.

## Statistics

- Each candidate gives a p-value under H0 ("not generated with this key"). The
  per-token Gumbel scores are Exponential(1), so their sum is Gamma(n, 1).
  vLLM's dual-key fusion uses the scaled-Gamma approximation from vLLM. All
  p-values are also kept in log space, so very small values do not underflow.
- With m candidates, the verdict uses the **Holm** step-down adjustment by
  default; `bonferroni` and `none` are also available. Holm and Bonferroni
  control the family-wise error rate under any dependence between candidates.
- A negative result on fewer than 200 scored tokens is reported as
  `inconclusive`, not `no_watermark_detected`. 200 tokens is where the Code of
  Practice draws the line for "very short text". The threshold can be changed
  with `--min-tokens`.
- `wmverify calibrate` reports the empirical FPR at several significance levels
  for each key and for the family-wise decision. It includes Wilson 95 % upper
  bounds and the KS distance of the p-values from uniform. The server attaches
  the matching key's calibration to expert results.

## How this maps to the EU Code of Practice (Art. 50 AI Act)

This section uses the final *Code of Practice on Transparency of AI-Generated
Content* ([Commission page](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content), final text published June 2026):

- **Sub-measure 2.1.1** lets a detection solution be offered as software or as
  a cloud API. wmverify provides both: a library and CLI, and an HTTP service.
- **Sub-measure 2.1.2** allows access to text-watermark detection to be
  restricted to verified expert users. This is what the `expert` tier and its
  hashed tokens are for.
- **Sub-measure 2.1.4** says a replacement detection solution must stay backward
  compatible with previously marked content. Retired keys and versioned scheme
  IDs exist for this.
- **Measure 2.3** asks that detection results say whether they rest on
  metadata, a watermark, forensic detection or other techniques. It also
  encourages tiered access to detailed results. Every response carries
  `evidence_basis: "watermark"`, a method statement and limitations.
- **Measure 3.2** (reliability) asks for measured error rates. The
  `calibrate` command does this.
- **Measure 3.4** (interoperability) calls for detection that works across
  marking techniques. wmverify is one vendor-neutral entry point for two
  engines' schemes.

**This is not legal advice.** Running wmverify does not by itself make a
provider compliant with Art. 50 AI Act or the Code of Practice.

## Tested against

Golden vectors (stored as data in [`tests/vectors/`](tests/vectors) so ports can reuse them):

- **vLLM:** all **23/23** cases of vLLM's own
  `tests/watermarking/watermarking_goldens.json` (commit `31ee956`) reproduce.
  This covers single and dual key, context widths 1/4/5/16, keys 0, 42, 2^32
  and 2^64-1, with and without deduplication, and a wrong-key negative. The
  token counts match exactly, and score and p-value match within vLLM's own
  1e-9 relative tolerance. The Philox compatibility vector from
  `test_prf.py` also matches bit-exact.
- **SGLang:** SGLang publishes no numeric goldens. 175 token hashes and 15
  dual-key coins follow its documented hash contract, and each one equals the
  independent `mmh3` (MurmurHash3 x86_32) C implementation. Six detection
  regression vectors are included.

Real-world check ([`realworld/run.py`](realworld/run.py), raw output in
[`realworld/results.json`](realworld/results.json)). This run uses 6 candidate
configurations: vLLM cw4, cw1 and dual-key, plus SGLang single, all on the real
Qwen3 tokenizer; and SGLang dual-key plus vLLM cw4 on the GPT-2 tokenizer.
Benign text was cut into 300-word chunks.

| Benign corpus | Chunks | Per-key FPR at p ≤ 0.01 (range over 6 keys) | Family-wise (Holm) FPR at 0.01 |
|---|---|---|---|
| Project Gutenberg, English (3 novels) | 1413 | 0.85 % – 1.42 % (worst Wilson 95 % upper: 2.2 %) | 0.78 % (11/1413) |
| Project Gutenberg, German (Faust I) | 112 | 0 % – 2.7 % | 1.8 % (2/112) |
| EU Code of Practice text | 52 | 0 % – 5.8 % | 1.9 % (1/52) |
| CPython `argparse.py` (source code) | 30 | 0 % – 3.3 % | 0 % (0/30) |

What the numbers show:

- On the large English corpus, empirical FPRs are close to the nominal 1 %.
  The worst key is at 1.42 %, which is within noise but slightly above nominal.
  This is consistent with vLLM's warning that the realised FPR is
  key-dependent. **Calibrate with your own key and traffic.**
- The smaller corpora are too small to give tight intervals.
- Ablation: turning context deduplication off (vLLM cw1) raises the FPR on
  repetitive source code to **10 %** (3/30), against 0 % with deduplication.
- Positive controls are **synthetic**. Token IDs come from the reference
  generators in `wmverify.simulate` driven by a random-logit toy model, not a
  real LLM; 30 sequences of 200 tokens per cell, routed through all 6
  candidates. Detection with the correct key identified was 30/30 for both
  engines at mean entropy 7.8 → 2.95 nats/token, and 30/30 for vLLM at 1.08
  and 0.63 nats. At 0.47 nats it fell to 28/30 (median log10 adjusted p
  −3.9). Real LLM text and edits will behave differently. A robustness report
  is planned for v0.2.
- Throughput: 48 documents/s (about 114k candidate-tokens/s) for 400-token
  documents against 6 candidates, including tokenization, in a single Python process on the development machine (Windows, CPU only).

Not tested: text actually produced by a running vLLM or SGLang server (no GPU
was available). vLLM's goldens and SGLang's documented contract are the
compatibility evidence.

## Troubleshooting tokenization

If detection differs between the original output and a copied or stored version,
check that the tokenizer file/revision matches the generating model and that the
text reached it unchanged, including whitespace and Unicode code points. Visually
identical text can have different encodings: `"cafe\u0301"` (a combining accent)
becomes `"caf\u00e9"` under NFC normalization. With a tokenizer that distinguishes
these spellings, the token IDs and detection score change. A tokenizer's own
normalizer may map both spellings to the same IDs; the effect is tokenizer-specific.

Preserve the original text and the tokenizer's normalizer configuration rather
than adding normalization before verification. If generation-time token IDs are
available, compare them with `TokenizerRegistry.encode()`; the library also accepts
`Verifier.verify(token_ids=ids, tokenizer=name)` to avoid retokenization. A changed
score alone does not prove a watermark or its absence, especially on short text.

The offline regression `test_unicode_normalization_changes_token_ids_and_score`
demonstrates the difference with a tiny local tokenizer and a public test key.

## Limitations and documented assumptions

- **SynthID-Text is not supported yet** (planned for v0.2, together with a
  robustness report covering homoglyphs, insertions, deletions and
  substitutions).
- vLLM detection pads the first contexts with `-1` and ignores the prompt,
  exactly like vLLM's `WatermarkDetector`. SGLang detection uses
  `prompt_token_ids` when given, following SGLang's prompt-alignment rule.
- The vLLM dual-key p-value for alpha values other than 0, 0.5 and 1 uses a
  pure-Python regularised upper incomplete gamma function in place of
  `torch.special.gammaincc`. It matches the goldens within 1e-9.
- Text must be tokenized exactly as the model tokenized its output. Unicode
  normalisation, whitespace changes or a different tokenizer revision lower
  the score. They cannot create false evidence.
- The p-values assume scored contexts are independent. Repeated structures
  across documents can make the FPR key-dependent, which is why `calibrate`
  exists.
- The reference generators in `wmverify.simulate` are for tests only. They are
  not the engines' GPU kernels.

## Development

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Licence: [MIT](LICENSE). Third-party
algorithm credits: [NOTICE](NOTICE).
