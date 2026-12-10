"""Regenerate the test vectors in tests/vectors/.

* vllm_goldens.json: derived from vLLM tests/watermarking/watermarking_goldens.json
  (Apache-2.0, copyright contributors to the vLLM project). Only the inputs and
  expected detection outputs are kept. Pass the path to that file as argv[1].
* sglang_vectors.json: generated from the SGLang hash contract as documented in
  docs/advanced_features/text_watermarking.mdx. Every hash is cross-checked
  against the independent `mmh3` C implementation of MurmurHash3 x86_32 before
  it is written. SGLang publishes no numeric golden file of its own.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import mmh3

from wmverify.schemes import (
    SglangGumbelDetector,
    parse_sglang_key,
    sglang_context_hash,
    sglang_position_coin,
    sglang_token_hash,
)
from wmverify.simulate import generate_sglang_gumbel, random_logits

OUT = Path(__file__).resolve().parent.parent / "tests" / "vectors"
VLLM_SOURCE = "https://github.com/vllm-project/vllm/blob/31ee9563f47de4586b86bfc47be879b5d165ebd7/tests/watermarking/watermarking_goldens.json"


SGLANG_SOURCE = (
    "https://github.com/sgl-project/sglang/blob/9562cf59e1fca4f5ae4ebddbc2063cf1a023ffb8/"
    "docs/docs/advanced_features/text_watermarking.mdx"
)


def mmh3_words(words):
    return mmh3.hash(struct.pack(f"<{len(words)}I", *words), 0, signed=False)


def vllm(path: str) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = []
    for cid, entry in sorted(data["candidates"].items()):
        conf = entry["configuration"]
        sc = conf["scheme_config"]
        params = {
            "context_width": sc["context_width"],
            "deduplicate_contexts": sc["detection_deduplicate_contexts"],
        }
        scheme = "vllm/gumbel/philox4x32-10-v1"
        if conf["scheme"] == "dual_key_gumbel":
            scheme = "vllm/dual_key_gumbel/philox4x32-10-v1"
            params["alpha"] = sc["detection_alpha"]
        cases.append(
            {
                "id": cid,
                "scheme": scheme,
                "key": conf["detection_key"],
                "params": params,
                "p_value_threshold": sc["p_value_threshold"],
                "token_ids": entry["generation"],
                "expected": {
                    k: entry["detection"][k]
                    for k in ("score", "p_value", "num_scored_tokens", "is_watermarked")
                },
            }
        )
    payload = {
        "source": VLLM_SOURCE,
        "source_schema_version": data["schema_version"],
        "license": "Apache-2.0 (vLLM project); derived subset",
        "tolerance": {"rel": 1e-9, "note": "vLLM GOLDEN_FLOAT_RTOL"},
        "prf_vectors": [
            {"key": 42, "context": [1, 2, 3, 4], "token": 7, "mantissa": 1661833},
            {"key": 42, "context": [1, 2, 3, 4], "token": 8, "mantissa": 10571167},
            {"key": 42, "context": [4, 5, 6, 7], "token": 7, "mantissa": 9742331},
            {"key": 42, "context": [4, 5, 6, 7], "token": 8, "mantissa": 13375724},
        ],
        "prf_vectors_source": "vLLM tests/watermarking/test_prf.py::test_philox_compatibility_vector",
        "cases": cases,
    }
    (OUT / "vllm_goldens.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def sglang() -> None:
    keys = ["0123456789abcdef", "fedcba9876543210", "0x1", "ffffffffffffffff", "8000000000000000"]
    contexts = [[], [0], [10, 11], [11, 10], [1, 2, 3, 4], [4294967295, 0, 7, 151643], list(range(64))]
    hashes = []
    for ctx in contexts:
        ch = sglang_context_hash(ctx)
        assert ch == mmh3_words(ctx), ctx
        for key in keys:
            k = parse_sglang_key(key)
            for token in (0, 1, 13, 151645, 4294967295):
                th = sglang_token_hash(k, ch, token)
                assert th == mmh3_words([k & 0xFFFFFFFF, k >> 32, ch, token])
                hashes.append(
                    {"key": key, "context": ctx, "token": token, "context_hash": ch, "token_hash": th}
                )
    coins = []
    for a, b in [(keys[0], keys[1]), (keys[2], keys[3]), (keys[4], keys[0])]:
        ka, kb = parse_sglang_key(a), parse_sglang_key(b)
        for ctx in contexts[:5]:
            ch = sglang_context_hash(ctx)
            c = sglang_position_coin(ka, kb, ch)
            assert c == mmh3_words([ka & 0xFFFFFFFF, ka >> 32, kb & 0xFFFFFFFF, kb >> 32, ch])
            coins.append({"key_a": a, "key_b": b, "context": ctx, "coin": c})

    detections = []

    def add(cid, token_ids, key, key_b=None, prompt=(), cw=4, mix=0.5):
        det = SglangGumbelDetector(key, key_b=key_b, mixing_probability=mix, context_window=cw)
        r = det.detect(token_ids, prompt)
        detections.append(
            {
                "id": cid,
                "key": key,
                "key_b": key_b,
                "mixing_probability": mix,
                "context_window": cw,
                "prompt_token_ids": list(prompt),
                "token_ids": token_ids,
                "expected": {
                    "num_contexts": r.num_scored_tokens,
                    "score": r.score,
                    "log_p_value": r.log_p_value,
                    "tokens_examined": r.tokens_examined,
                    "repeated_contexts": r.repeated_contexts,
                },
            }
        )

    lm = random_logits(256, 3.0, seed=1)
    wm = generate_sglang_gumbel(keys[0], lm, 120, seed=2)
    add("single-key-watermarked", wm, keys[0])
    add("single-key-wrong-key", wm, keys[1])
    prompt = [5, 6, 7]
    wm_p = generate_sglang_gumbel(keys[0], random_logits(256, 3.0, 3), 80, prompt_token_ids=prompt, seed=4)
    add("single-key-with-short-prompt", wm_p, keys[0], prompt=prompt)
    dual = generate_sglang_gumbel(keys[0], random_logits(256, 3.0, 5), 120, key_b=keys[1], seed=6)
    add("dual-key-watermarked", dual, keys[0], key_b=keys[1])
    add("dual-key-single-key-detector", dual, keys[0])
    rep = [1, 2, 3] * 20
    add("repeated-cw1", rep, keys[0], cw=1)
    payload = {
        "source": SGLANG_SOURCE,
        "note": (
            "hashes cross-checked against mmh3 (MurmurHash3 x86_32, seed 0); "
            "detections are wmverify regression vectors"
        ),
        "hashes": hashes,
        "coins": coins,
        "detections": detections,
    }
    (OUT / "sglang_vectors.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        vllm(sys.argv[1])
    sglang()
    print("ok")
