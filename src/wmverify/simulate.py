"""Reference *generators* for positive controls (tests, examples, calibration).

These mirror the engines' CPU reference sampling paths closely enough to
produce text the detectors must flag, using any per-step logits function (for
example a toy random model). They are not bit-exact replicas of the engines'
GPU kernels and must not be used to watermark production output.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from .prf import philox_uniform
from .schemes import (
    derive_vllm_key,
    parse_sglang_key,
    parse_vllm_key,
    sglang_context_hash,
    sglang_position_coin,
    sglang_token_hash,
)

LogitsFn = Callable[[list[int]], np.ndarray]


def random_logits(vocab_size: int, scale: float, seed: int) -> LogitsFn:
    """A toy 'model': i.i.d. normal logits per step; ``scale`` controls entropy."""
    rng = np.random.default_rng(seed)

    def fn(_history: list[int]) -> np.ndarray:
        return rng.normal(size=vocab_size) * scale

    return fn


def _sample(logits: np.ndarray, rng: np.random.Generator) -> int:
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))


def generate_vllm_gumbel(
    key: str | int,
    logits_fn: LogitsFn,
    num_tokens: int,
    context_width: int = 4,
    alpha: float | None = None,
    seed: int = 0,
) -> list[int]:
    """Gumbel-max sampling with the vLLM Philox PRF (``alpha`` set = dual-key routing).

    Repeated contexts are sampled without the watermark (``single_turn`` dedup).
    """
    k = parse_vllm_key(key)
    keys = [k] if alpha is None else [derive_vllm_key(k, b"key_a"), derive_vllm_key(k, b"key_b")]
    rng = np.random.default_rng(seed)
    out: list[int] = []
    seen: set[tuple[int, ...]] = set()
    for _ in range(num_tokens):
        logits = np.asarray(logits_fn(out), dtype=np.float64)
        context = tuple(([-1] * context_width + out)[-context_width:])
        if context in seen:
            out.append(_sample(logits, rng))
            continue
        seen.add(context)
        prf_key = keys[0] if alpha is None or rng.random() >= alpha else keys[1]
        vocab = np.arange(len(logits))
        ctx = np.tile(np.asarray(context, dtype=np.int64), (len(logits), 1))
        u = philox_uniform(prf_key, ctx, vocab).astype(np.float64)
        u = np.maximum(u, np.finfo(np.float32).tiny)
        out.append(int(np.argmax(logits - np.log(-np.log(u)))))
    return out


def generate_sglang_gumbel(
    key: str | int,
    logits_fn: LogitsFn,
    num_tokens: int,
    context_window: int = 4,
    key_b: str | int | None = None,
    mixing_probability: float = 0.5,
    prompt_token_ids: Sequence[int] = (),
    seed: int = 0,
) -> list[int]:
    """Aaronson-Gumbel selection ``argmax log(u_i) / p_i`` with the SGLang hash contract."""
    ka = parse_sglang_key(key)
    kb = parse_sglang_key(key_b) if key_b is not None else None
    threshold = int(mixing_probability * 2**32)
    rng = np.random.default_rng(seed)
    prompt = list(prompt_token_ids)
    out: list[int] = []
    seen: set[int] = set()
    for _ in range(num_tokens):
        logits = np.asarray(logits_fn(out), dtype=np.float64)
        history = prompt + out
        if len(history) < context_window and not prompt:
            out.append(_sample(logits, rng))
            continue
        context = history[-context_window:]
        context_hash = sglang_context_hash(context)
        if context_hash in seen:
            out.append(_sample(logits, rng))
            continue
        seen.add(context_hash)
        use = ka
        if kb is not None and sglang_position_coin(ka, kb, context_hash) >= threshold:
            use = kb
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        best, best_score = 0, -math.inf
        for token, p in enumerate(probs):
            if p <= 0:
                continue
            u = (sglang_token_hash(use, context_hash, token) + 0.5) / 2**32
            score = math.log(u) / p
            if score > best_score:
                best, best_score = token, score
        out.append(best)
    return out
