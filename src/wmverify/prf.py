"""Keyed pseudorandom functions used by engine-native text watermarks.

Two families are implemented without torch:

* ``philox_uniform``: the vLLM ``philox4x32-10-v1`` input mapping
  (``vllm/v1/watermarking/prfs/philox.py``). Philox4x32-10 itself is defined in
  Salmon et al., "Parallel random numbers: as easy as 1, 2, 3" (SC'11,
  https://doi.org/10.1145/2063384.2063405).
* ``murmur3_words``: the SGLang Gumbel "hash contract"
  (``docs/advanced_features/text_watermarking.mdx``), which is MurmurHash3
  x86_32 with seed 0 over the little-endian bytes of unsigned 32-bit words.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

MASK32 = 0xFFFFFFFF

# Philox4x32 constants (Salmon et al. 2011) and vLLM domain separators.
_PHILOX_M0 = np.uint64(0xD2511F53)
_PHILOX_M1 = np.uint64(0xCD9E8D57)
_PHILOX_W0 = 0x9E3779B9
_PHILOX_W1 = 0xBB67AE85
_CONTEXT_DOMAIN = 0x574D4358  # "WMCX"
_TOKEN_DOMAIN = 0x574D544B  # "WMTK"
_M32 = np.uint64(MASK32)
_S32 = np.uint64(32)

U64Array = npt.NDArray[np.uint64]


def _mulhilo32(multiplier: np.uint64, values: U64Array) -> tuple[U64Array, U64Array]:
    # values < 2**32 and multiplier < 2**32, so the product fits in uint64.
    product = values * multiplier
    return product >> _S32, product & _M32


def philox4x32_10(
    counter: tuple[U64Array, U64Array, U64Array, U64Array],
    key: tuple[U64Array, U64Array],
) -> tuple[U64Array, U64Array, U64Array, U64Array]:
    """Philox4x32 with 10 rounds on uint64 arrays holding 32-bit words."""
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        hi0, lo0 = _mulhilo32(_PHILOX_M0, c0)
        hi1, lo1 = _mulhilo32(_PHILOX_M1, c2)
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0) & _M32, lo1, (hi0 ^ c3 ^ k1) & _M32, lo0
        if round_index != 9:
            k0 = (k0 + np.uint64(_PHILOX_W0)) & _M32
            k1 = (k1 + np.uint64(_PHILOX_W1)) & _M32
    return c0, c1, c2, c3


def philox_words(key: int, contexts: npt.ArrayLike, token_ids: npt.ArrayLike) -> U64Array:
    """Return the raw 32-bit Philox output for each (context row, token) pair.

    ``contexts`` has shape ``(n, context_width)`` and may contain ``-1`` padding
    (it is reduced modulo 2**32 exactly like vLLM). ``token_ids`` has shape ``(n,)``.
    """
    if not 0 <= key <= 2**64 - 1:
        raise ValueError("Philox keys must fit in 64 bits")
    ctx = (np.asarray(contexts, dtype=np.int64) & MASK32).astype(np.uint64)
    if ctx.ndim != 2:
        raise ValueError("contexts must be a 2-D array")
    tokens = (np.asarray(token_ids, dtype=np.int64) & MASK32).astype(np.uint64)
    n, width = ctx.shape
    if tokens.shape != (n,):
        raise ValueError("token_ids must have one entry per context row")
    key0 = np.full(n, key & MASK32, dtype=np.uint64)
    key1 = np.full(n, key >> 32, dtype=np.uint64)
    state = (
        np.full(n, _CONTEXT_DOMAIN, dtype=np.uint64),
        np.full(n, width, dtype=np.uint64),
        np.zeros(n, dtype=np.uint64),
        np.zeros(n, dtype=np.uint64),
    )
    for offset in range(0, width, 4):
        block = [
            ctx[:, offset + i] if offset + i < width else np.full(n, MASK32 - i, dtype=np.uint64)
            for i in range(4)
        ]
        counter = (
            (state[0] ^ block[0]) & _M32,
            (state[1] ^ block[1]) & _M32,
            (state[2] ^ block[2]) & _M32,
            (state[3] ^ block[3]) & _M32,
        )
        state = philox4x32_10(counter, ((key0 ^ np.uint64(offset)) & _M32, key1))
    outputs = philox4x32_10(
        (tokens >> np.uint64(2), state[0], state[1], state[2]),
        ((key0 ^ state[3]) & _M32, (key1 ^ np.uint64(_TOKEN_DOMAIN)) & _M32),
    )
    word_index = tokens & np.uint64(3)
    out = outputs[0].copy()
    for index in range(1, 4):
        out = np.where(word_index == index, outputs[index], out)
    return out


def uint32_to_uniform(words: U64Array) -> npt.NDArray[np.float32]:
    """vLLM ``uint32_to_uniform``: top 24 bits, mapped into (0, 1), as float32."""
    mantissas = (words & _M32) >> np.uint64(8)
    return ((mantissas.astype(np.float64) + 1.0) / (2**24 + 1)).astype(np.float32)


def philox_uniform(key: int, contexts: npt.ArrayLike, token_ids: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """vLLM ``PhiloxPRF(key).uniform(contexts, token_ids[:, None])`` flattened."""
    return uint32_to_uniform(philox_words(key, contexts, token_ids))


def _rotl32(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (32 - shift))) & MASK32


def murmur3_words(words: Sequence[int]) -> int:
    """MurmurHash3 x86_32 (seed 0) over little-endian uint32 words."""
    state = 0
    for word in words:
        value = (int(word) * 0xCC9E2D51) & MASK32
        value = (_rotl32(value, 15) * 0x1B873593) & MASK32
        state = (_rotl32(state ^ value, 13) * 5 + 0xE6546B64) & MASK32
    state ^= 4 * len(words)
    state ^= state >> 16
    state = (state * 0x85EBCA6B) & MASK32
    state ^= state >> 13
    state = (state * 0xC2B2AE35) & MASK32
    return state ^ (state >> 16)
