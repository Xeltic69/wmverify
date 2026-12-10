from __future__ import annotations

from pathlib import Path

import pytest

from wmverify.keyring import KeyEntry, Keyring, KeySource
from wmverify.simulate import generate_sglang_gumbel, generate_vllm_gumbel, random_logits

VECTORS = Path(__file__).parent / "vectors"


@pytest.fixture
def wordlevel_tokenizer(tmp_path: Path) -> Path:
    """A tiny offline tokenizer.json (word level) built with the tokenizers package."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {f"w{i}": i for i in range(256)}
    vocab["[UNK]"] = 256
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return path


def ids_to_text(ids: list[int]) -> str:
    return " ".join(f"w{i}" for i in ids)


@pytest.fixture
def ring(tmp_path: Path, wordlevel_tokenizer: Path) -> Keyring:
    (tmp_path / "k1.key").write_text("42\n", encoding="utf-8")
    r = Keyring(tokenizers={"toy": {"file": wordlevel_tokenizer.name}}, path=tmp_path / "keyring.json")
    r.add(
        KeyEntry(
            "vllm-2026a",
            "vllm/gumbel/philox4x32-10-v1",
            KeySource(key_file="k1.key"),
            "toy",
            {"context_width": 4},
            valid_from="2026-08-01",
        )
    )
    r.add(
        KeyEntry(
            "vllm-dual",
            "vllm/dual_key_gumbel/philox4x32-10-v1",
            KeySource(key="7"),
            "toy",
            {"context_width": 4, "alpha": 0.1},
        )
    )
    r.add(KeyEntry("sglang-a", "sglang/gumbel/murmur3-x86_32-v1", KeySource(key="0123456789abcdef"), "toy"))
    r.save()
    return r


def vllm_tokens(key: str, n: int = 250, seed: int = 0, alpha: float | None = None) -> list[int]:
    return generate_vllm_gumbel(key, random_logits(256, 3.0, seed), n, alpha=alpha, seed=seed + 100)


def sglang_tokens(key: str, n: int = 250, seed: int = 0, key_b: str | None = None) -> list[int]:
    return generate_sglang_gumbel(key, random_logits(256, 3.0, seed), n, key_b=key_b, seed=seed + 100)
