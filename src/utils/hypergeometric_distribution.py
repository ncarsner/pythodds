"""Hypergeometric probabilities for sampling without replacement."""

from __future__ import annotations

import argparse
import sys
from decimal import ROUND_05UP, Decimal, localcontext
from math import comb


def _support(N: int, K: int, n: int) -> tuple[int, int]:
    """Return the smallest and largest possible numbers of successes."""
    if N <= 0:
        raise ValueError("--population must be positive")
    if not 0 <= K <= N:
        raise ValueError("--successes-in-pop must be between 0 and the population")
    if not 0 <= n <= N:
        raise ValueError("--draws must be between 0 and the population")
    return max(0, n - (N - K)), min(K, n)


def hypergeo_pmf(k: int, N: int, K: int, n: int) -> float:
    """P(X = k) in n draws from N items containing K successes."""
    low, high = _support(N, K, n)
    if not low <= k <= high:
        return 0.0
    return comb(K, k) * comb(N - K, n - k) / comb(N, n)


def _below(k: int, N: int, K: int, n: int, ways: int) -> int:
    """Count hands with fewer than k successes, starting at the count for k."""
    count = 0
    for i in range(k, max(0, n - (N - K)), -1):
        # Step from C(K, i) C(N-K, n-i) to the count for i-1, exactly.
        ways = ways * i * (N - K - n + i) // ((K - i + 1) * (n - i + 1))
        count += ways
    return count


def _counts(k: int, N: int, K: int, n: int) -> tuple[int, int, int, int]:
    """Numerators for X = k, X <= k, X >= k, and their common denominator."""
    low, high = _support(N, K, n)
    if k < low:
        return 0, 0, 1, 1
    if k > high:
        return 0, 1, 0, 1

    total = comb(N, n)
    exact = comb(K, k) * comb(N - K, n - k)
    # Sum the shorter tail. More than k successes means fewer than n-k
    # failures. Subtract integer counts before division to retain tiny tails.
    if k - low <= high - k:
        below = _below(k, N, K, n, exact)
        above = total - below - exact
    else:
        above = _below(n - k, N, N - K, n, exact)
        below = total - above - exact
    return exact, below + exact, above + exact, total


def hypergeo_cdf_le(k: int, N: int, K: int, n: int) -> float:
    """P(X <= k) in n draws without replacement."""
    _, le, _, total = _counts(k, N, K, n)
    return le / total


def hypergeo_cdf_ge(k: int, N: int, K: int, n: int) -> float:
    """P(X >= k) in n draws without replacement."""
    _, _, ge, total = _counts(k, N, K, n)
    return ge / total


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hypergeometric probabilities for sampling without replacement.",
        epilog="Example: hypergeo -N 52 -K 4 -n 5 -k 2",
    )
    parser.add_argument(
        "-N", "--population", type=int, required=True, help="total population size"
    )
    parser.add_argument(
        "-K",
        "--successes-in-pop",
        type=int,
        required=True,
        help="number of successes in the population",
    )
    parser.add_argument(
        "-n", "--draws", type=int, required=True, help="number of items drawn"
    )
    parser.add_argument(
        "-k", "--observed", type=int, required=True, help="success count to evaluate"
    )
    parser.add_argument(
        "--precision", type=int, default=6, help="decimal places (default: 6)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    k, N, K, n = args.observed, args.population, args.successes_in_pop, args.draws
    precision = args.precision
    try:
        if precision < 0:
            raise ValueError("--precision must be non-negative")
        exact, le, ge, total = _counts(k, N, K, n)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Hypergeometric distribution (N={N}, K={K}, n={n})")
    for op, count in (("=", exact), ("<=", le), (">=", ge)):
        # Keep tails below float range. ROUND_05UP prevents the intermediate
        # division from creating a false tie when formatting rounds again.
        with localcontext(prec=precision + 2, rounding=ROUND_05UP):
            p = Decimal(count) / total
        style = "e" if 0 < p <= Decimal("0.5").scaleb(-precision) else "f"
        print(f"P(X {op} {k}): {p:.{precision}{style}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
