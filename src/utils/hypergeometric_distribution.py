#!/usr/bin/env python3
"""Command-line utility for the hypergeometric distribution.

Models the number of successes in a sample drawn without replacement from a
finite population.  Counts are kept as exact integers via ``math.comb`` and
divided once at the end, so neither tail loses precision to cancellation.
Pure Python, with no external dependencies.

Usage examples:
  hypergeo -N 52 -K 4 -n 5 -k 2
  hypergeo -N 100 -K 10 -n 15 -k 2 --precision 4
"""

from __future__ import annotations

import argparse
import math
import sys

from src.utils.probability_values import format_p_value

# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def _validate_population(N: int, K: int, n: int) -> None:
    """Raise if the population, success, and draw counts are inconsistent."""
    if N < 1:
        raise ValueError(f"population N must be >= 1, got {N}")
    if not 0 <= K <= N:
        raise ValueError(f"successes K must be in [0, {N}], got {K}")
    if not 0 <= n <= N:
        raise ValueError(f"draws n must be in [0, {N}], got {n}")


def _support(N: int, K: int, n: int) -> tuple[int, int]:
    """Smallest and largest possible number of successes in the sample."""
    return max(0, n - (N - K)), min(K, n)


def _samples_at_most(k: int, N: int, K: int, n: int) -> int:
    """Number of samples containing at most ``k`` successes, exactly."""
    low, high = _support(N, K, n)
    if k < low:
        return 0
    term = math.comb(K, low) * math.comb(N - K, n - low)
    total = term
    for i in range(low, min(k, high)):
        # Ratio of consecutive terms; the division is always exact.
        term = term * (K - i) * (n - i) // ((i + 1) * (N - K - n + i + 1))
        total += term
    return total


def hypergeo_pmf(k: int, N: int, K: int, n: int) -> float:
    """Probability mass function P(X = k).

    Args:
        k: Number of successes in the sample.
        N: Population size; must be >= 1.
        K: Number of successes in the population; must be in [0, N].
        n: Number of items drawn; must be in [0, N].

    Returns:
        C(K, k) * C(N - K, n - k) / C(N, n), or 0.0 if ``k`` is impossible.

    Raises:
        ValueError: If ``N``, ``K``, or ``n`` is out of range.
    """
    _validate_population(N, K, n)
    low, high = _support(N, K, n)
    if not low <= k <= high:
        return 0.0
    return math.comb(K, k) * math.comb(N - K, n - k) / math.comb(N, n)


def hypergeo_cdf_le(k: int, N: int, K: int, n: int) -> float:
    """Lower tail P(X <= k), including ``k``.

    Args:
        k: Number of successes in the sample.
        N: Population size; must be >= 1.
        K: Number of successes in the population; must be in [0, N].
        n: Number of items drawn; must be in [0, N].

    Returns:
        P(X <= k) in [0, 1].

    Raises:
        ValueError: If ``N``, ``K``, or ``n`` is out of range.
    """
    _validate_population(N, K, n)
    return _samples_at_most(k, N, K, n) / math.comb(N, n)


def hypergeo_cdf_ge(k: int, N: int, K: int, n: int) -> float:
    """Upper tail P(X >= k), including ``k``.

    The complement is taken between integers, before the division, so small
    upper tails keep full precision.

    Args:
        k: Number of successes in the sample.
        N: Population size; must be >= 1.
        K: Number of successes in the population; must be in [0, N].
        n: Number of items drawn; must be in [0, N].

    Returns:
        P(X >= k) in [0, 1].

    Raises:
        ValueError: If ``N``, ``K``, or ``n`` is out of range.
    """
    _validate_population(N, K, n)
    total = math.comb(N, n)
    return (total - _samples_at_most(k - 1, N, K, n)) / total


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Argument list (uses ``sys.argv`` when ``None``).

    Returns:
        Parsed :class:`argparse.Namespace`.
    """
    parser = argparse.ArgumentParser(
        description="Hypergeometric distribution calculator (draws without replacement).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Exactly 2 aces in a 5-card hand
  hypergeo -N 52 -K 4 -n 5 -k 2

  # 10 defective items in a batch of 100: chance a sample of 15 has at least 2
  hypergeo -N 100 -K 10 -n 15 -k 2
""",
    )
    parser.add_argument(
        "-N",
        "--population",
        type=int,
        required=True,
        metavar="INT",
        help="population size",
    )
    parser.add_argument(
        "-K",
        "--successes-in-pop",
        type=int,
        required=True,
        metavar="INT",
        help="number of successes in the population",
    )
    parser.add_argument(
        "-n",
        "--draws",
        type=int,
        required=True,
        metavar="INT",
        help="number of items drawn without replacement",
    )
    parser.add_argument(
        "-k",
        "--observed",
        type=int,
        required=True,
        metavar="INT",
        help="number of successes in the sample",
    )
    parser.add_argument(
        "--precision",
        "-P",
        type=int,
        default=6,
        metavar="PREC",
        help="decimal places for output (default: 6)",
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------


def format_report(k: int, N: int, K: int, n: int, precision: int) -> str:
    """Format the three probabilities for ``k`` observed successes.

    An impossible outcome prints as plain zero.  A possible one never does:
    small values switch to scientific notation, and anything below double
    precision prints as an upper bound.

    Args:
        k: Number of successes in the sample.
        N: Population size.
        K: Number of successes in the population.
        n: Number of items drawn.
        precision: Decimal places for the probabilities.

    Returns:
        Multi-line string ready to print.
    """
    low, high = _support(N, K, n)

    def fmt(value: float, possible: bool) -> str:
        return format_p_value(value, precision) if possible else f"{0:.{precision}f}"

    return "\n".join(
        [
            f"Hypergeometric distribution  (N={N}, K={K}, n={n})",
            "",
            f"  P(X = {k}):   {fmt(hypergeo_pmf(k, N, K, n), low <= k <= high)}",
            f"  P(X <= {k}):  {fmt(hypergeo_cdf_le(k, N, K, n), k >= low)}",
            f"  P(X >= {k}):  {fmt(hypergeo_cdf_ge(k, N, K, n), k <= high)}",
        ]
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the hypergeometric distribution CLI.

    Args:
        argv: Argument list override for testing (uses ``sys.argv`` when ``None``).

    Returns:
        0 on success, 2 on input error.
    """
    args = parse_args(argv)
    try:
        if args.precision < 0:
            raise ValueError("--precision must be non-negative")
        report = format_report(
            args.observed,
            args.population,
            args.successes_in_pop,
            args.draws,
            args.precision,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
