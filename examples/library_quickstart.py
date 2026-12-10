"""Library quickstart: build a keyring in memory and test token IDs.

Run: python examples/library_quickstart.py
"""

from wmverify import KeyEntry, Keyring, KeySource, Verifier, create_detector
from wmverify.simulate import generate_vllm_gumbel, random_logits

# 1) One scheme, one key: the detector alone (no keyring, no tokenizer).
tokens = generate_vllm_gumbel("42", random_logits(4096, 3.0, seed=1), 200)
result = create_detector("vllm/gumbel/philox4x32-10-v1", "42", {"context_width": 4}).detect(tokens)
print(f"single detector: n={result.num_scored_tokens} p={result.p_value:.3g}")

# 2) Several candidate configurations with Holm correction.
ring = Keyring(tokenizers={"toy": {"file": "unused.json"}})
ring.add(KeyEntry("old", "vllm/gumbel/philox4x32-10-v1", KeySource(key="42"), "toy", status="retired"))
ring.add(KeyEntry("new", "vllm/gumbel/philox4x32-10-v1", KeySource(key="4242"), "toy"))
ring.add(KeyEntry("sg", "sglang/gumbel/murmur3-x86_32-v1", KeySource(key="0123456789abcdef"), "toy"))
report = Verifier(ring).verify(token_ids=tokens, tokenizer="toy")
print("verdict:", report.verdict, "matched:", report.best.entry.id if report.best else None)
print("public view:", report.to_dict("public")["match"])
