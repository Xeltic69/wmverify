"""Positive and negative controls with the reference generators."""

from __future__ import annotations

import numpy as np
import pytest

from wmverify.schemes import (
    SglangGumbelDetector,
    VllmDualKeyGumbelDetector,
    VllmGumbelDetector,
    create_detector,
    derive_vllm_key,
    parse_vllm_key,
)

from .conftest import sglang_tokens, vllm_tokens


def test_vllm_gumbel_positive_and_wrong_key():
    toks = vllm_tokens("42", 200)
    assert VllmGumbelDetector("42").detect(toks).p_value < 1e-20
    assert VllmGumbelDetector("43").detect(toks).p_value > 1e-4


def test_vllm_dual_key_positive():
    toks = vllm_tokens("7", 200, seed=3, alpha=0.1)
    assert VllmDualKeyGumbelDetector("7", alpha=0.1).detect(toks).p_value < 1e-15
    # a single-key detector with the base key sees no signal
    assert VllmGumbelDetector("7").detect(toks).p_value > 1e-4


def test_sglang_single_and_dual():
    toks = sglang_tokens("abc", 200, seed=1)
    assert SglangGumbelDetector("abc").detect(toks).p_value < 1e-20
    assert SglangGumbelDetector("abd").detect(toks).p_value > 1e-4
    dual = sglang_tokens("abc", 200, seed=2, key_b="def")
    r = SglangGumbelDetector("abc", key_b="def").detect(dual)
    assert r.p_value < 1e-20
    assert set(r.details) >= {"key_a_partition", "key_b_partition", "key_a_all_positions"}


def test_cross_engine_keys_do_not_match():
    toks = vllm_tokens("42", 200)
    assert SglangGumbelDetector("2a").detect(toks).p_value > 1e-4


def test_random_tokens_p_values_look_uniform():
    rng = np.random.default_rng(5)
    ps = [VllmGumbelDetector("42").detect(rng.integers(0, 50000, 100).tolist()).p_value for _ in range(200)]
    assert 0.3 < float(np.mean(ps)) < 0.7
    assert sum(p <= 0.05 for p in ps) <= 25


def test_empty_and_invalid_input():
    r = VllmGumbelDetector("1").detect([])
    assert (r.p_value, r.num_scored_tokens) == (1.0, 0)
    with pytest.raises(ValueError):
        VllmGumbelDetector("1").detect([-5])
    with pytest.raises(ValueError):
        VllmGumbelDetector("1").detect([True])
    with pytest.raises(ValueError):
        parse_vllm_key("0x10")
    with pytest.raises(ValueError):
        parse_vllm_key(str(2**64))
    with pytest.raises(ValueError):
        create_detector("vllm/gumbel/philox4x32-10-v1", "1", {"alpha": 0.1})
    with pytest.raises(ValueError):
        create_detector("nope/v1", "1")
    with pytest.raises(ValueError):
        SglangGumbelDetector("xyz")
    with pytest.raises(ValueError):
        SglangGumbelDetector("1", context_window=65)


def test_derive_key_is_sha256_prefix():
    import hashlib

    expected = int.from_bytes(hashlib.sha256(b"key_a" + (42).to_bytes(8, "big")).digest()[:8], "big")
    assert derive_vllm_key(42, b"key_a") == expected


def test_dedup_counts_repeats():
    r = VllmGumbelDetector("1", context_width=1).detect([5, 5, 5, 5])
    assert r.num_scored_tokens == 2 and r.repeated_contexts == 2
    r = VllmGumbelDetector("1", context_width=1, deduplicate_contexts=False).detect([5, 5, 5, 5])
    assert r.num_scored_tokens == 4
