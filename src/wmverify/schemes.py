"""Engine-native watermark detectors with versioned scheme IDs.

A scheme ID names the engine, the algorithm and the exact PRF input mapping:

* ``vllm/gumbel/philox4x32-10-v1``
* ``vllm/dual_key_gumbel/philox4x32-10-v1``
* ``sglang/gumbel/murmur3-x86_32-v1`` (single key, or dual key with ``key_b``)

If an engine changes its mapping, a new ID (``-v2``) is added and the old one
stays, so previously marked text remains detectable.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .prf import MASK32, murmur3_words, philox_uniform
from .stats import (
    gamma_log_sf_integer_shape,
    gamma_sf_integer_shape,
    log_gammaincc,
)

VLLM_GUMBEL = "vllm/gumbel/philox4x32-10-v1"
VLLM_DUAL_KEY_GUMBEL = "vllm/dual_key_gumbel/philox4x32-10-v1"
SGLANG_GUMBEL = "sglang/gumbel/murmur3-x86_32-v1"

SGLANG_MAX_CONTEXT_WINDOW = 64
SGLANG_MAX_CONTEXTS = 4096


@dataclass(frozen=True)
class DetectionResult:
    """Outcome of testing one token sequence against one candidate configuration."""

    scheme: str
    score: float
    p_value: float
    log_p_value: float
    num_scored_tokens: int
    tokens_examined: int
    repeated_contexts: int
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def z_score(self) -> float:
        n = self.num_scored_tokens
        return 0.0 if n == 0 else (self.score - n) / math.sqrt(n)


class Detector:
    scheme: str = ""

    def detect(self, token_ids: Sequence[int], prompt_token_ids: Sequence[int] = ()) -> DetectionResult:
        raise NotImplementedError


def _validate_tokens(values: Iterable[int]) -> list[int]:
    out = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("token IDs must be integers")
        if not 0 <= int(value) <= MASK32:
            raise ValueError("token IDs must be unsigned 32-bit integers")
        out.append(int(value))
    return out


def parse_vllm_key(value: str | int) -> int:
    """vLLM keys are decimal integers in [0, 2**64 - 1] (``WatermarkConfig.key``)."""
    if isinstance(value, bool):
        raise ValueError("vLLM key must be an integer")
    if isinstance(value, str):
        text = value.strip()
        if not text.isdigit() or len(text) > 20:
            raise ValueError("vLLM key must be a decimal integer")
        value = int(text)
    if not 0 <= value <= 2**64 - 1:
        raise ValueError("vLLM key must be between 0 and 2**64 - 1")
    return value


def parse_sglang_key(value: str | int) -> int:
    """SGLang keys are 1-16 hex digits, optional ``0x``; returned as unsigned 64-bit."""
    if isinstance(value, int) and not isinstance(value, bool):
        if not -(2**63) <= value <= 2**64 - 1:
            raise ValueError("SGLang key must fit in 64 bits")
        return value & 0xFFFFFFFFFFFFFFFF
    if not isinstance(value, str):
        raise ValueError("SGLang key must be a hex string")
    digits = value[2:] if value.lower().startswith("0x") else value
    if not 1 <= len(digits) <= 16 or any(c not in "0123456789abcdefABCDEF" for c in digits):
        raise ValueError("SGLang key must contain 1 to 16 hex digits")
    return int(digits, 16)


def derive_vllm_key(key: int, domain: bytes) -> int:
    """vLLM ``derive_watermark_key``: first 8 bytes of SHA-256(domain || key_be64)."""
    digest = hashlib.sha256(domain + key.to_bytes(8, "big")).digest()
    return int.from_bytes(digest[:8], "big")


def _vllm_contexts(
    token_ids: Sequence[int], width: int, deduplicate: bool
) -> tuple[np.ndarray, np.ndarray, int]:
    contexts: list[tuple[int, ...]] = []
    targets: list[int] = []
    seen: set[tuple[int, ...]] = set()
    repeated = 0
    prefix = [-1] * width
    for token in token_ids:
        context = tuple(prefix[-width:])
        if deduplicate and context in seen:
            repeated += 1
        else:
            seen.add(context)
            contexts.append(context)
            targets.append(token)
        prefix.append(token)
    ctx = np.asarray(contexts, dtype=np.int64).reshape(-1, width)
    return ctx, np.asarray(targets, dtype=np.int64), repeated


def _log_p(p: float, fallback: Callable[[], float]) -> float:
    return math.log(p) if p > 0 else fallback()


class VllmGumbelDetector(Detector):
    """vLLM ``GumbelWatermarkDetector`` (Philox PRF) without torch."""

    scheme = VLLM_GUMBEL

    def __init__(self, key: str | int, context_width: int = 4, deduplicate_contexts: bool = True):
        if isinstance(context_width, bool) or not isinstance(context_width, int):
            raise ValueError("context_width must be an integer")
        if context_width < 1:
            raise ValueError("context_width must be positive")
        self.key = parse_vllm_key(key)
        self.context_width = context_width
        self.deduplicate_contexts = bool(deduplicate_contexts)

    def _token_scores(self, prf_key: int, ctx: np.ndarray, targets: np.ndarray) -> np.ndarray:
        uniforms = philox_uniform(prf_key, ctx, targets)
        return -np.log1p(-uniforms.astype(np.float64))

    def detect(self, token_ids: Sequence[int], prompt_token_ids: Sequence[int] = ()) -> DetectionResult:
        # vLLM's detector pads with -1 instead of using the prompt.
        tokens = _validate_tokens(token_ids)
        ctx, targets, repeated = _vllm_contexts(tokens, self.context_width, self.deduplicate_contexts)
        n = len(targets)
        if n == 0:
            return DetectionResult(self.scheme, 0.0, 1.0, 0.0, 0, len(tokens), repeated)
        score = float(np.sum(self._token_scores(self.key, ctx, targets)))
        p = gamma_sf_integer_shape(score, n)
        log_p = _log_p(p, lambda: gamma_log_sf_integer_shape(score, n))
        return DetectionResult(self.scheme, score, p, log_p, n, len(tokens), repeated)


class VllmDualKeyGumbelDetector(VllmGumbelDetector):
    """vLLM ``DualKeyGumbelWatermarkDetector`` (weighted early fusion)."""

    scheme = VLLM_DUAL_KEY_GUMBEL

    def __init__(
        self,
        key: str | int,
        context_width: int = 4,
        deduplicate_contexts: bool = True,
        alpha: float = 0.1,
    ):
        super().__init__(key, context_width, deduplicate_contexts)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = float(alpha)
        self.key_a = derive_vllm_key(self.key, b"key_a")
        self.key_b = derive_vllm_key(self.key, b"key_b")

    def detect(self, token_ids: Sequence[int], prompt_token_ids: Sequence[int] = ()) -> DetectionResult:
        tokens = _validate_tokens(token_ids)
        ctx, targets, repeated = _vllm_contexts(tokens, self.context_width, self.deduplicate_contexts)
        n = len(targets)
        if n == 0:
            return DetectionResult(self.scheme, 0.0, 1.0, 0.0, 0, len(tokens), repeated)
        s_a = self._token_scores(self.key_a, ctx, targets)
        s_b = self._token_scores(self.key_b, ctx, targets)
        alpha = self.alpha
        score = float(np.sum(s_a * (1 - alpha) + s_b * alpha))
        variance = (1 - alpha) ** 2 + alpha**2
        if alpha in (0, 0.5, 1):
            shape = round(n / variance)
            p = gamma_sf_integer_shape(score / variance, shape)
            log_p = _log_p(p, lambda: gamma_log_sf_integer_shape(score / variance, shape))
        else:
            log_p = log_gammaincc(n / variance, score / variance)
            p = math.exp(log_p)
        return DetectionResult(
            self.scheme,
            score,
            p,
            log_p,
            n,
            len(tokens),
            repeated,
            {"alpha": alpha},
        )


def sglang_context_hash(token_ids: Sequence[int]) -> int:
    return murmur3_words([int(t) & MASK32 for t in token_ids])


def sglang_token_hash(key: int, context_hash: int, token_id: int) -> int:
    return murmur3_words((key & MASK32, (key >> 32) & MASK32, context_hash, token_id))


def sglang_position_coin(key_a: int, key_b: int, context_hash: int) -> int:
    return murmur3_words(
        (key_a & MASK32, (key_a >> 32) & MASK32, key_b & MASK32, (key_b >> 32) & MASK32, context_hash)
    )


def _sglang_score(key: int, context_hash: int, token_id: int) -> float:
    uniform = (sglang_token_hash(key, context_hash, token_id) + 0.5) / 2**32
    return -math.log1p(-uniform)


def _gamma_stats(scores: Sequence[float]) -> dict[str, float]:
    n = len(scores)
    if n == 0:
        return {"num_contexts": 0, "score": 0.0, "z_score": 0.0, "p_value": 1.0, "log_p_value": 0.0}
    score = math.fsum(scores)
    log_p = gamma_log_sf_integer_shape(score, n)
    return {
        "num_contexts": n,
        "score": score,
        "z_score": (score - n) / math.sqrt(n),
        "p_value": math.exp(log_p),
        "log_p_value": log_p,
    }


class SglangGumbelDetector(Detector):
    """SGLang Aaronson-Gumbel detector following the documented hash contract."""

    scheme = SGLANG_GUMBEL

    def __init__(
        self,
        key: str | int,
        key_b: str | int | None = None,
        mixing_probability: float = 0.5,
        context_window: int = 4,
        max_contexts: int = SGLANG_MAX_CONTEXTS,
    ):
        if not 0 < mixing_probability < 1:
            raise ValueError("mixing_probability must be strictly between 0 and 1")
        if not isinstance(context_window, int) or not 1 <= context_window <= SGLANG_MAX_CONTEXT_WINDOW:
            raise ValueError("context_window must be an integer from 1 to 64")
        if not isinstance(max_contexts, int) or not 1 <= max_contexts <= SGLANG_MAX_CONTEXTS:
            raise ValueError("max_contexts must be an integer from 1 to 4096")
        self.key_a = parse_sglang_key(key)
        self.key_b = parse_sglang_key(key_b) if key_b is not None else None
        self.mixing_threshold = int(mixing_probability * 2**32)
        self.context_window = context_window
        self.max_contexts = max_contexts

    def detect(self, token_ids: Sequence[int], prompt_token_ids: Sequence[int] = ()) -> DetectionResult:
        prompt = _validate_tokens(prompt_token_ids)
        completion = _validate_tokens(token_ids)
        width = self.context_window
        tokens = prompt[-width:] + completion
        start = min(len(prompt), width)
        # Without prompt IDs, the first `width` contexts contain unknown tokens.
        first = start if prompt else min(width, len(completion))
        seen: set[tuple[int, ...]] = set()
        scores_a: list[float] = []
        scores_b: list[float] = []
        part_a: list[float] = []
        part_b: list[float] = []
        repeated = 0
        examined = first - start
        for position in range(first, len(tokens)):
            examined = position - start + 1
            context = tuple(tokens[max(0, position - width) : position])
            if context in seen:
                repeated += 1
                continue
            seen.add(context)
            context_hash = sglang_context_hash(context)
            score_a = _sglang_score(self.key_a, context_hash, tokens[position])
            scores_a.append(score_a)
            if self.key_b is not None:
                score_b = _sglang_score(self.key_b, context_hash, tokens[position])
                scores_b.append(score_b)
                coin = sglang_position_coin(self.key_a, self.key_b, context_hash)
                if coin < self.mixing_threshold:
                    part_a.append(score_a)
                else:
                    part_b.append(score_b)
            if len(seen) == self.max_contexts:
                break
        dual = self.key_b is not None
        combined = _gamma_stats(part_a + part_b if dual else scores_a)
        details: dict[str, Any] = {
            "prefix_limit_reached": len(seen) == self.max_contexts,
            "skipped_initial_tokens": first - start,
        }
        if dual:
            details["key_a_all_positions"] = _gamma_stats(scores_a)
            details["key_b_all_positions"] = _gamma_stats(scores_b)
            details["key_a_partition"] = _gamma_stats(part_a)
            details["key_b_partition"] = _gamma_stats(part_b)
        return DetectionResult(
            self.scheme,
            combined["score"],
            combined["p_value"],
            combined["log_p_value"],
            int(combined["num_contexts"]),
            examined,
            repeated,
            details,
        )


@dataclass(frozen=True)
class SchemeInfo:
    id: str
    engine: str
    algorithm: str
    prf: str
    params: tuple[str, ...]
    source: str


SCHEMES: dict[str, SchemeInfo] = {
    VLLM_GUMBEL: SchemeInfo(
        VLLM_GUMBEL,
        "vllm",
        "gumbel",
        "philox4x32-10-v1",
        ("context_width", "deduplicate_contexts"),
        "https://github.com/vllm-project/vllm/blob/main/vllm/v1/watermarking/gumbel.py",
    ),
    VLLM_DUAL_KEY_GUMBEL: SchemeInfo(
        VLLM_DUAL_KEY_GUMBEL,
        "vllm",
        "dual_key_gumbel",
        "philox4x32-10-v1",
        ("context_width", "deduplicate_contexts", "alpha"),
        "https://github.com/vllm-project/vllm/blob/main/vllm/v1/watermarking/gumbel.py",
    ),
    SGLANG_GUMBEL: SchemeInfo(
        SGLANG_GUMBEL,
        "sglang",
        "gumbel",
        "murmur3-x86_32-v1",
        ("mixing_probability", "context_window", "max_contexts"),
        "https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/text_watermarking.mdx",
    ),
}


def create_detector(
    scheme: str,
    key: str | int,
    params: Mapping[str, Any] | None = None,
    key_b: str | int | None = None,
) -> Detector:
    """Build a detector for ``scheme`` with ``params`` (unknown params are rejected)."""
    params = dict(params or {})
    info = SCHEMES.get(scheme)
    if info is None:
        raise ValueError(f"unknown scheme {scheme!r}; known: {', '.join(SCHEMES)}")
    unknown = set(params) - set(info.params)
    if unknown:
        raise ValueError(f"unknown parameters for {scheme}: {', '.join(sorted(unknown))}")
    if scheme == VLLM_GUMBEL:
        if key_b is not None:
            raise ValueError("vLLM gumbel takes a single key; use the dual_key scheme")
        return VllmGumbelDetector(key, **params)
    if scheme == VLLM_DUAL_KEY_GUMBEL:
        if key_b is not None:
            raise ValueError("vLLM dual-key derives both keys from one key")
        return VllmDualKeyGumbelDetector(key, **params)
    return SglangGumbelDetector(key, key_b=key_b, **params)
