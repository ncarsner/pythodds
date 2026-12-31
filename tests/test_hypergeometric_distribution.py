"""Tests for the hypergeometric distribution utility."""

import math

import pytest

from src.utils.hypergeometric_distribution import (
    hypergeo_cdf_ge,
    hypergeo_cdf_le,
    hypergeo_pmf,
    main,
)

FUNCTIONS = (hypergeo_pmf, hypergeo_cdf_le, hypergeo_cdf_ge)

# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "N, K, n",
    [
        (52, 4, 5),
        (100, 10, 15),
        (20, 15, 10),  # at least 5 successes are forced
        (20_000, 60, 150),  # gene-set enrichment scale
        (3_000, 1_500, 1_000),
    ],
)
def test_matches_scipy_across_support(N, K, n):
    stats = pytest.importorskip("scipy.stats")
    low, high = max(0, n - (N - K)), min(K, n)
    for k in range(low, high + 1, max(1, (high - low) // 20)):
        for got, want in (
            (hypergeo_pmf(k, N, K, n), stats.hypergeom.pmf(k, N, K, n)),
            (hypergeo_cdf_le(k, N, K, n), stats.hypergeom.cdf(k, N, K, n)),
            (hypergeo_cdf_ge(k, N, K, n), stats.hypergeom.sf(k - 1, N, K, n)),
        ):
            assert got == pytest.approx(want, rel=1e-8, abs=1e-290)


def test_known_card_probability():
    """Exactly 2 aces: 6 pairs of aces times C(48, 3) = 17,296 other cards."""
    assert hypergeo_pmf(2, 52, 4, 5) == 6 * 17_296 / 2_598_960


def test_far_upper_tail_does_not_cancel():
    """One sample in C(100, 50) is all successes; 1 - cdf would give 0."""
    assert hypergeo_cdf_ge(50, 100, 50, 50) == 1 / math.comb(100, 50)


def test_outside_support():
    # N=10, K=8, n=5: between 3 and 5 successes are possible.
    assert [f(2, 10, 8, 5) for f in FUNCTIONS] == [0.0, 0.0, 1.0]
    assert [f(6, 10, 8, 5) for f in FUNCTIONS] == [0.0, 1.0, 0.0]


def test_degenerate_samples():
    assert [f(0, 10, 4, 0) for f in FUNCTIONS] == [1.0, 1.0, 1.0]
    assert [f(4, 10, 4, 10) for f in FUNCTIONS] == [1.0, 1.0, 1.0]
    assert [f(0, 10, 0, 3) for f in FUNCTIONS] == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize(
    "N, K, n, message",
    [
        (0, 0, 0, "population N"),
        (10, -1, 5, "successes K"),
        (10, 11, 5, "successes K"),
        (10, 5, -1, "draws n"),
        (10, 5, 11, "draws n"),
    ],
)
def test_invalid_population_raises(function, N, K, n, message):
    with pytest.raises(ValueError, match=message):
        function(1, N, K, n)


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------


def test_main_reports_three_probabilities(capsys):
    assert main(["-N", "52", "-K", "4", "-n", "5", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "P(X = 2):   0.039930" in out
    assert "P(X <= 2):  0.998245" in out
    assert "P(X >= 2):  0.041684" in out


def test_main_long_options_and_precision(capsys):
    args = "--population 100 --successes-in-pop 10 --draws 15 --observed 2"
    assert main([*args.split(), "--precision", "4"]) == 0
    assert "P(X >= 2):  0.4625" in capsys.readouterr().out


def test_main_distinguishes_rare_from_impossible(capsys):
    sample = ["-N", "4000", "-K", "2000", "-n", "2000", "-k"]
    assert main([*sample, "2000"]) == 0
    assert "P(X >= 2000):  <2e-308" in capsys.readouterr().out
    assert main([*sample, "2001"]) == 0
    assert "P(X >= 2001):  0.000000" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, message",
    [(["-K", "11"], "successes K"), (["-K", "5", "--precision", "-1"], "--precision")],
)
def test_main_invalid_input_returns_2(extra, message, capsys):
    assert main(["-N", "10", "-n", "5", "-k", "1", *extra]) == 2
    captured = capsys.readouterr()
    assert message in captured.err
    assert captured.out == ""
