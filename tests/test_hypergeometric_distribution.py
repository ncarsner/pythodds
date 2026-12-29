"""Sampling without replacement, checked against individual hands."""

from itertools import combinations
from math import comb

import pytest

from src.utils.hypergeometric_distribution import (
    hypergeo_cdf_ge,
    hypergeo_cdf_le,
    hypergeo_pmf,
    main,
)


def test_small_populations_by_enumeration():
    # Count outcomes directly, including draws that must contain successes.
    for N in range(1, 8):
        for K in range(N + 1):
            for n in range(N + 1):
                counts = [
                    sum(card < K for card in hand) for hand in combinations(range(N), n)
                ]
                for k in range(-1, n + 2):
                    assert hypergeo_pmf(k, N, K, n) == counts.count(k) / len(counts)
                    assert hypergeo_cdf_le(k, N, K, n) == sum(
                        x <= k for x in counts
                    ) / len(counts)
                    assert hypergeo_cdf_ge(k, N, K, n) == sum(
                        x >= k for x in counts
                    ) / len(counts)


def test_rare_hands_keep_both_tails():
    expected = 1 / comb(100, 50)
    assert hypergeo_cdf_ge(50, 100, 50, 50) == expected
    assert hypergeo_cdf_le(0, 100, 50, 50) == expected


def test_aces_in_a_five_card_hand(capsys):
    assert main(["-N", "52", "-K", "4", "-n", "5", "-k", "2"]) == 0
    output = capsys.readouterr().out
    assert "P(X = 2): 0.039930" in output
    assert "P(X <= 2): 0.998245" in output
    assert "P(X >= 2): 0.041684" in output


def test_audit_with_long_options(capsys):
    args = (
        "--population 100 --successes-in-pop 10 --draws 15 --observed 2 --precision 4"
    )
    assert main(args.split()) == 0
    assert "P(X >= 2): 0.4625" in capsys.readouterr().out


def test_precision_avoids_double_rounding(capsys):
    args = "-N 103 -K 11 -n 1 -k 1 --precision 26"
    assert main(args.split()) == 0
    assert "P(X = 1): 0.10679611650485436893203883" in capsys.readouterr().out


def test_cli_distinguishes_rare_from_impossible(capsys):
    args = ["-N", "16000", "-K", "8000", "-n", "8000", "-k"]
    assert main([*args, "8000"]) == 0
    assert "P(X >= 8000): 5.250445e-4815" in capsys.readouterr().out
    assert main([*args, "8001"]) == 0
    assert "P(X >= 8001): 0.000000" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args, option",
    [
        ("-N 0 -K 0 -n 0 -k 0", "--population"),
        ("-N 5 -K -1 -n 2 -k 1", "--successes-in-pop"),
        ("-N 5 -K 6 -n 2 -k 1", "--successes-in-pop"),
        ("-N 5 -K 1 -n -1 -k 1", "--draws"),
        ("-N 5 -K 1 -n 6 -k 1", "--draws"),
        ("-N 5 -K 1 -n 2 -k 1 --precision -1", "--precision"),
    ],
)
def test_invalid_inputs(args, option, capsys):
    assert main(args.split()) == 2
    captured = capsys.readouterr()
    assert option in captured.err
    assert captured.out == ""
