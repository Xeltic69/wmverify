from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from wmverify.keyring import KeyEntry, Keyring, KeyringError, KeySource, generate_key
from wmverify.verifier import Verifier

from .conftest import ids_to_text, sglang_tokens, vllm_tokens


def test_unicode_normalization_changes_token_ids_and_score(tmp_path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    # An offline tokenizer with distinct IDs for visually equivalent spellings.
    original = "cafe\u0301"
    normalized = unicodedata.normalize("NFC", original)
    assert normalized == "caf\u00e9" and original != normalized
    tok = Tokenizer(WordLevel({original: 0, normalized: 1, "[UNK]": 2}, unk_token="[UNK]"))
    tok.save(str(tmp_path / "unicode.json"))
    keyring = Keyring(tokenizers={"unicode": {"file": "unicode.json"}}, path=tmp_path / "keyring.json")
    keyring.add(KeyEntry("test-key", "vllm/gumbel/philox4x32-10-v1", KeySource(key="42"), "unicode"))
    verifier = Verifier(keyring)

    assert verifier.tokenizers.encode("unicode", original) == [0]
    assert verifier.tokenizers.encode("unicode", normalized) == [1]
    raw = verifier.verify(text=original).best.result
    nfc = verifier.verify(text=normalized).best.result
    direct = verifier.verify(token_ids=[0], tokenizer="unicode").best.result
    assert raw.log_p_value == direct.log_p_value
    assert raw.log_p_value != nfc.log_p_value


def test_roundtrip_and_no_key_in_public_view(ring: Keyring):
    loaded = Keyring.load(ring.path)
    assert [e.id for e in loaded.entries] == ["vllm-2026a", "vllm-dual", "sglang-a"]
    view = json.dumps([e.public_view() for e in loaded.entries])
    assert "0123456789abcdef" not in view and "key_file" not in view


def test_key_sources(tmp_path: Path, ring: Keyring, monkeypatch: pytest.MonkeyPatch):
    v = Verifier(ring)
    assert v.detector(ring.get("vllm-2026a")).key == 42
    monkeypatch.setenv("WMV_TEST_KEY", "99")
    ring.add(KeyEntry("env", "vllm/gumbel/philox4x32-10-v1", KeySource(key_env="WMV_TEST_KEY"), "toy"))
    assert v.detector(ring.get("env")).key == 99
    ring.add(KeyEntry("missing", "vllm/gumbel/philox4x32-10-v1", KeySource(key_env="WMV_NOT_SET_X"), "toy"))
    with pytest.raises(KeyringError):
        v.detector(ring.get("missing"))


def test_validation_errors(ring: Keyring):
    with pytest.raises(KeyringError):
        ring.add(KeyEntry("vllm-2026a", "vllm/gumbel/philox4x32-10-v1", KeySource(key="1"), "toy"))
    with pytest.raises(KeyringError):
        ring.add(KeyEntry("x", "vllm/gumbel/philox4x32-10-v1", KeySource(key="1", key_env="A"), "toy"))
    with pytest.raises(KeyringError):
        ring.add(KeyEntry("y", "vllm/gumbel/philox4x32-10-v1", KeySource(key="1"), "nope"))
    with pytest.raises(KeyringError):
        ring.add(
            KeyEntry(
                "z", "vllm/gumbel/philox4x32-10-v1", KeySource(key="1"), "toy", source_b=KeySource(key="2")
            )
        )
    with pytest.raises(KeyringError):
        Keyring.from_json({"format": "other"})


def test_rotation_keeps_old_key_detectable(ring: Keyring):
    old_text = ids_to_text(vllm_tokens("42", 250))
    ring.rotate("vllm-2026a", "vllm-2026b", KeySource(key="4242"), today="2026-12-01")
    ring.save()
    loaded = Keyring.load(ring.path)
    old = loaded.get("vllm-2026a")
    assert (old.status, old.retired_at) == ("retired", "2026-12-01")
    new = loaded.get("vllm-2026b")
    assert new.params == {"context_width": 4} and new.valid_from == "2026-12-01"
    report = Verifier(loaded).verify(text=old_text)
    assert report.verdict == "watermark_detected" and report.best.entry.id == "vllm-2026a"
    active_only = Verifier(loaded, include_retired=False).verify(text=old_text)
    assert active_only.verdict == "no_watermark_detected"
    with pytest.raises(KeyringError):
        loaded.rotate("vllm-2026a", "again", KeySource(key="1"))


def test_verifier_routes_to_the_right_candidate(ring: Keyring):
    v = Verifier(ring)
    report = v.verify(text=ids_to_text(sglang_tokens("0123456789abcdef", 250, seed=4)))
    assert report.verdict == "watermark_detected"
    assert report.best.entry.id == "sglang-a"
    assert len(report.outcomes) == 3
    d = report.to_dict("expert")
    assert d["evidence_basis"] == "watermark"
    assert d["match"]["key"]["id"] == "sglang-a"
    assert d["candidates"][2]["adjusted_p_value"] <= 3 * d["candidates"][2]["p_value"] + 1e-300
    pub = report.to_dict("public")
    assert "candidates" not in pub and "key" not in pub["match"]
    assert pub["match"] == {"engine": "sglang", "scheme": "sglang/gumbel/murmur3-x86_32-v1"}


def test_verifier_token_ids_and_verdicts(ring: Keyring):
    v = Verifier(ring)
    dual = vllm_tokens("7", 250, seed=9, alpha=0.1)
    assert v.verify(token_ids=dual, tokenizer="toy").best.entry.id == "vllm-dual"
    import random

    rnd = random.Random(1)
    benign = [rnd.randrange(256) for _ in range(300)]
    assert v.verify(token_ids=benign, tokenizer="toy").verdict == "no_watermark_detected"
    assert v.verify(token_ids=benign[:50], tokenizer="toy").verdict == "inconclusive"
    assert v.verify(token_ids=benign, tokenizer="other").verdict == "no_candidates"
    with pytest.raises(ValueError):
        v.verify(token_ids=benign)
    with pytest.raises(ValueError):
        v.verify()


def test_candidate_errors_are_reported(ring: Keyring):
    ring.add(KeyEntry("broken", "vllm/gumbel/philox4x32-10-v1", KeySource(key_file="nope.key"), "toy"))
    report = Verifier(ring).verify(text=ids_to_text(vllm_tokens("42", 250)))
    assert report.verdict == "watermark_detected"
    assert any(o.error and "nope.key" in o.error for o in report.outcomes)


def test_generate_key():
    assert int(generate_key("vllm/gumbel/philox4x32-10-v1")) < 2**64
    assert len(generate_key("sglang/gumbel/murmur3-x86_32-v1")) == 16
