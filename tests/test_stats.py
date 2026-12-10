from __future__ import annotations

import math

import pytest

from wmverify.stats import (
    adjust_log_pvalues,
    adjust_pvalues,
    gamma_log_sf_integer_shape,
    gamma_sf_integer_shape,
    gammaincc,
    log_gammaincc,
)


@pytest.mark.parametrize(
    "n,x", [(1, 0.5), (1, 3.0), (5, 2.0), (5, 9.0), (64, 60.0), (64, 120.0), (300, 500.0)]
)
def test_gammaincc_matches_integer_closed_form(n, x):
    assert math.isclose(gammaincc(n, x), gamma_sf_integer_shape(x, n), rel_tol=1e-11)
    assert math.isclose(log_gammaincc(n, x), gamma_log_sf_integer_shape(x, n), rel_tol=1e-11)


def test_exponential_tail():
    # Gamma(1, 1) is Exponential(1): P[X >= x] = exp(-x)
    assert math.isclose(gammaincc(1.0, 2.5), math.exp(-2.5), rel_tol=1e-14)
    # Gamma(0.5, 1): Q(0.5, x) = erfc(sqrt(x))
    assert math.isclose(gammaincc(0.5, 2.0), math.erfc(math.sqrt(2.0)), rel_tol=1e-12)
    assert math.isclose(gammaincc(0.5, 0.1), math.erfc(math.sqrt(0.1)), rel_tol=1e-12)


def test_log_survival_does_not_underflow():
    lp = gamma_log_sf_integer_shape(5000.0, 1000)
    assert math.isfinite(lp) and lp < -1000
    assert gamma_sf_integer_shape(0.0, 10) == 1.0


def test_holm_and_bonferroni():
    p = [0.01, 0.04, 0.03, 0.005]
    assert adjust_pvalues(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.02])
    # Holm: sorted 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, 0.04*1=0.04 -> monotone 0.06
    assert adjust_pvalues(p, "holm") == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert adjust_pvalues(p, "none") == p
    logs = adjust_log_pvalues([math.log(x) for x in p], "holm")
    assert [math.exp(x) for x in logs] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    with pytest.raises(ValueError):
        adjust_pvalues(p, "bh")  # type: ignore[arg-type]
