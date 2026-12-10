"""Golden vectors: vLLM's own goldens (bit-exact) and the SGLang hash contract."""

from __future__ import annotations

import json
import math
import struct

import numpy as np
import pytest

from wmverify.prf import philox_words
from wmverify.schemes import (
    SglangGumbelDetector,
    create_detector,
    parse_sglang_key,
    sglang_context_hash,
    sglang_position_coin,
    sglang_token_hash,
)

from .conftest import VECTORS

VLLM = json.loads((VECTORS / "vllm_goldens.json").read_text(encoding="utf-8"))
SGLANG = json.loads((VECTORS / "sglang_vectors.json").read_text(encoding="utf-8"))
RTOL = VLLM["tolerance"]["rel"]


def test_vllm_golden_file_complete():
    assert len(VLLM["cases"]) == 23
    assert {c["scheme"] for c in VLLM["cases"]} == {
        "vllm/gumbel/philox4x32-10-v1",
        "vllm/dual_key_gumbel/philox4x32-10-v1",
    }


@pytest.mark.parametrize("vector", VLLM["prf_vectors"], ids=lambda v: f"{v['context']}-{v['token']}")
def test_vllm_philox_compatibility_vector(vector):
    word = philox_words(vector["key"], np.array([vector["context"]]), np.array([vector["token"]]))
    assert int(word[0]) >> 8 == vector["mantissa"]


@pytest.mark.parametrize("case", VLLM["cases"], ids=lambda c: c["id"])
def test_vllm_detection_goldens(case):
    result = create_detector(case["scheme"], case["key"], case["params"]).detect(case["token_ids"])
    exp = case["expected"]
    assert result.num_scored_tokens == exp["num_scored_tokens"]
    assert math.isclose(result.score, exp["score"], rel_tol=RTOL)
    assert math.isclose(result.p_value, exp["p_value"], rel_tol=RTOL)
    assert (result.p_value <= case["p_value_threshold"]) == exp["is_watermarked"]


@pytest.mark.parametrize(
    "vector", SGLANG["hashes"][::7], ids=lambda v: f"{v['key']}-{len(v['context'])}-{v['token']}"
)
def test_sglang_hash_contract(vector):
    ch = sglang_context_hash(vector["context"])
    assert ch == vector["context_hash"]
    assert sglang_token_hash(parse_sglang_key(vector["key"]), ch, vector["token"]) == vector["token_hash"]


def test_sglang_all_hashes_and_coins():
    for v in SGLANG["hashes"]:
        ch = sglang_context_hash(v["context"])
        assert sglang_token_hash(parse_sglang_key(v["key"]), ch, v["token"]) == v["token_hash"]
    for v in SGLANG["coins"]:
        ch = sglang_context_hash(v["context"])
        coin = sglang_position_coin(parse_sglang_key(v["key_a"]), parse_sglang_key(v["key_b"]), ch)
        assert coin == v["coin"]


def test_sglang_contract_is_murmurhash3_x86_32():
    mmh3 = pytest.importorskip("mmh3")
    for v in SGLANG["hashes"]:
        words = v["context"]
        assert v["context_hash"] == mmh3.hash(struct.pack(f"<{len(words)}I", *words), 0, signed=False)
        k = parse_sglang_key(v["key"])
        packed = struct.pack("<4I", k & 0xFFFFFFFF, k >> 32, v["context_hash"], v["token"])
        assert v["token_hash"] == mmh3.hash(packed, 0, signed=False)


@pytest.mark.parametrize("case", SGLANG["detections"], ids=lambda c: c["id"])
def test_sglang_detection_vectors(case):
    det = SglangGumbelDetector(
        case["key"],
        key_b=case["key_b"],
        mixing_probability=case["mixing_probability"],
        context_window=case["context_window"],
    )
    r = det.detect(case["token_ids"], case["prompt_token_ids"])
    exp = case["expected"]
    assert r.num_scored_tokens == exp["num_contexts"]
    assert r.tokens_examined == exp["tokens_examined"]
    assert r.repeated_contexts == exp["repeated_contexts"]
    assert math.isclose(r.score, exp["score"], rel_tol=1e-12)
    assert math.isclose(r.log_p_value, exp["log_p_value"], rel_tol=1e-12)


def test_sglang_signed_and_unsigned_keys_agree():
    assert parse_sglang_key("ffffffffffffffff") == parse_sglang_key(-1) == 2**64 - 1
