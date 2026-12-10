"""Null distributions and multiple-testing corrections.

Under the null hypothesis (text not generated with the tested key) each
per-token Gumbel score ``-log(1 - u)`` is Exponential(1), so the sum of ``n``
scores is Gamma(n, 1). Both vLLM and SGLang report the upper tail.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

Correction = Literal["holm", "bonferroni", "none"]


def gamma_sf_integer_shape(score: float, shape: int) -> float:
    """P[Gamma(shape, 1) >= score] for integer ``shape``.

    Port of vLLM ``_gamma_survival_integer_shape`` (same operation order so the
    result matches vLLM's golden vectors to ~1e-15 relative).
    """
    if shape <= 0 or score <= 0:
        return 1.0
    log_score = math.log(score)
    log_term = 0.0
    max_log_term = 0.0
    log_terms = [log_term]
    for index in range(1, shape):
        log_term += log_score - math.log(index)
        log_terms.append(log_term)
        max_log_term = max(max_log_term, log_term)
    log_sum = max_log_term + math.log(sum(math.exp(term - max_log_term) for term in log_terms))
    return min(1.0, math.exp(min(0.0, -score + log_sum)))


def gamma_log_sf_integer_shape(score: float, shape: int) -> float:
    """log P[Gamma(shape, 1) >= score]; port of SGLang ``_gamma_log_survival``."""
    if shape <= 0 or score <= 0:
        return 0.0
    log_score = math.log(score)
    terms = [k * log_score - math.lgamma(k + 1) for k in range(shape)]
    peak = max(terms)
    tail = -score + peak + math.log(math.fsum(math.exp(t - peak) for t in terms))
    return min(0.0, tail)


def _log_gammainc_series(a: float, x: float) -> float:
    """log of the regularised lower incomplete gamma P(a, x) by series (x < a + 1)."""
    term = 1.0 / a
    total = term
    denom = a
    for _ in range(10_000):
        denom += 1.0
        term *= x / denom
        total += term
        if abs(term) < abs(total) * 1e-17:
            break
    return math.log(total) - x + a * math.log(x) - math.lgamma(a)


def _log_gammaincc_cf(a: float, x: float) -> float:
    """log of Q(a, x) by Lentz's continued fraction (x >= a + 1)."""
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.log(h) - x + a * math.log(x) - math.lgamma(a)


def log_gammaincc(a: float, x: float) -> float:
    """log of the regularised upper incomplete gamma function Q(a, x), a > 0."""
    if a <= 0:
        raise ValueError("shape must be positive")
    if x <= 0:
        return 0.0
    if x < a + 1.0:
        lower = math.exp(_log_gammainc_series(a, x))
        return math.log1p(-lower) if lower < 1.0 else -math.inf
    return _log_gammaincc_cf(a, x)


def gammaincc(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x) (``torch.special.gammaincc``)."""
    return math.exp(log_gammaincc(a, x))


def adjust_pvalues(p_values: Sequence[float], method: Correction = "holm") -> list[float]:
    """Family-wise error rate adjustment across candidate configurations.

    ``holm``: Holm (1979) step-down, uniformly more powerful than Bonferroni and
    valid under arbitrary dependence. ``bonferroni``: ``min(1, m * p)``.
    """
    m = len(p_values)
    if method == "none" or m == 0:
        return list(p_values)
    if method == "bonferroni":
        return [min(1.0, m * p) for p in p_values]
    if method != "holm":
        raise ValueError(f"unknown correction {method!r}")
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def adjust_log_pvalues(log_p: Sequence[float], method: Correction = "holm") -> list[float]:
    """Same as :func:`adjust_pvalues` but on natural-log p-values (no underflow)."""
    m = len(log_p)
    if method == "none" or m == 0:
        return list(log_p)
    if method == "bonferroni":
        return [min(0.0, math.log(m) + lp) for lp in log_p]
    if method != "holm":
        raise ValueError(f"unknown correction {method!r}")
    order = sorted(range(m), key=lambda i: log_p[i])
    adjusted = [0.0] * m
    running = -math.inf
    for rank, index in enumerate(order):
        running = max(running, min(0.0, math.log(m - rank) + log_p[index]))
        adjusted[index] = running
    return adjusted
