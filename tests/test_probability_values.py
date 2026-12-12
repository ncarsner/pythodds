"""
Tests for probability_values.py (pvalue CLI tool)

Tests cover:
- Z-test for proportions
- Binomial exact test
- Chi-squared goodness-of-fit test
- t-test for means
- Helper functions (normal_cdf, quantiles, etc.)
- CLI argument validation
- Sweep mode
- main() function
"""

import io
import math
import sys
from unittest.mock import patch

import pytest

from src.utils.probability_values import (
    binomial_cdf_le,
    binomial_exact_test,
    binomial_pmf,
    binomial_sf_ge,
    chi2_goodness_of_fit,
    erfinv_approx,
    format_p_value,
    main,
    normal_cdf,
    normal_quantile,
    normal_sf,
    parse_args,
    t_quantile_approx,
    t_test_mean,
    validate_args,
    z_test_proportion,
)

# --- Test helper functions ---


@pytest.mark.parametrize(
    "x", [1.0, -1.0, 1.5, -1.5], ids=["x=1.0", "x=-1.0", "x=1.5", "x=-1.5"]
)
def test_erfinv_approx_invalid(x):
    """Test erfinv_approx raises error for |x| >= 1."""
    with pytest.raises(ValueError, match="erfinv input must be in"):
        erfinv_approx(x)


@pytest.mark.parametrize(
    "p,expected",
    [
        (0.000001, -6.0),
        (0.999999, 6.0),
    ],
    ids=["very_low", "very_high"],
)
def test_normal_quantile_extreme(p, expected):
    """Test normal quantile with extreme values."""
    assert normal_quantile(p) == expected


@pytest.mark.parametrize("p", [0.0, 1.0, -0.5, 1.5], ids=["p=0", "p=1", "p<0", "p>1"])
def test_normal_quantile_invalid(p):
    """Test normal quantile raises error for invalid probabilities."""
    with pytest.raises(ValueError, match="Probability must be in"):
        normal_quantile(p)


def test_normal_quantile_fallback():
    """Test normal quantile fallback when erfinv raises error."""
    with patch(
        "src.utils.probability_values.erfinv_approx", side_effect=ValueError("Mock")
    ):
        assert normal_quantile(0.3) == -5.0
        assert normal_quantile(0.7) == 5.0


def test_t_quantile_large_df():
    """Test t-quantile converges to normal for large df."""
    z = normal_quantile(0.975)
    t = t_quantile_approx(0.975, 2000)
    assert abs(t - z) < 0.05


@pytest.mark.parametrize(
    "df,p",
    [
        (10, 0.975),
        (30, 0.95),
        (100, 0.99),
        (5, 0.75),
    ],
    ids=["df=10", "df=30", "df=100", "df=5"],
)
def test_t_quantile_small_df(df, p):
    """Test t-quantile using Hill's approximation for small/medium df."""
    # Test that Hill's approximation produces reasonable values
    t = t_quantile_approx(p, df)
    # t-quantile should be larger than z-quantile for same p (heavier tails)
    z = normal_quantile(p)
    if p > 0.5:
        assert t >= z  # For upper tail
    else:
        assert t <= z  # For lower tail
    # Result should be finite and reasonable
    assert abs(t) < 100


@pytest.mark.parametrize("df", [0, -1], ids=["df=0", "df=-1"])
def test_t_quantile_invalid_df(df):
    """Test t-quantile raises error for invalid df."""
    with pytest.raises(ValueError, match="Degrees of freedom must be positive"):
        t_quantile_approx(0.5, df)


def test_chi2_goodness_of_fit_rejects_single_category():
    """A one-category test has df = 0 and no chi-square distribution.

    This replaces a test of `chi2_cdf_approx`, the Wilson-Hilferty
    approximation removed in #69. That function's own df guard is no longer
    reachable from the CLI; what matters is that the test itself refuses a
    degenerate input rather than reporting a p-value for df = 0.
    """
    with pytest.raises(ValueError):
        chi2_goodness_of_fit([10.0], [10.0])


# --- Test binomial functions ---


@pytest.mark.parametrize(
    "n,k,p,expected",
    [
        (10, -1, 0.5, 0.0),
        (10, 11, 0.5, 0.0),
        (10, 0, 0.0, 1.0),
        (10, 5, 0.0, 0.0),
        (10, 10, 1.0, 1.0),
        (10, 5, 1.0, 0.0),
    ],
    ids=["k<0", "k>n", "p=0_k=0", "p=0_k>0", "p=1_k=n", "p=1_k<n"],
)
def test_binomial_pmf_edge_cases(n, k, p, expected):
    """Test binomial PMF edge cases."""
    assert binomial_pmf(n, k, p) == expected


def test_binomial_pmf_log_prob_bounds():
    """Test binomial PMF handles edge cases in log probability calculation."""
    # Test that extremely small probabilities clamp to 0.0
    result = binomial_pmf(5000, 4999, 0.0001)
    assert result == 0.0

    # Test reasonable probability remains in valid range
    result = binomial_pmf(100, 50, 0.5)
    assert 0 < result < 1


def test_binomial_pmf_extreme_overflow():
    """Test binomial PMF handles the defensive log_prob > 700 case."""
    # Use mocking to simulate a numerical error that produces log_prob > 700

    # Patch lgamma to return values that would make log_prob > 700
    with patch("src.utils.probability_values.math.lgamma") as mock_lgamma:
        # Set up lgamma to return values that create log_prob > 700
        # lgamma(n+1) - lgamma(k+1) - lgamma(n-k+1) could theoretically be large
        mock_lgamma.side_effect = lambda x: 1000 if x == 11 else 0

        # This should trigger the log_prob > 700 branch and return 1.0
        result = binomial_pmf(10, 5, 0.5)
        assert result == 1.0


def test_binomial_cdf_le():
    """Test binomial CDF."""
    # P(X <= 0) when p=0 should be 1
    assert binomial_cdf_le(10, 0, 0.0) == 1.0

    # P(X <= k) where k >= n should be 1
    assert binomial_cdf_le(10, 10, 0.5) == 1.0

    # P(X <= k) where k < 0 should be 0
    assert binomial_cdf_le(10, -1, 0.5) == 0.0


# --- Test z-test ---


def test_z_test_proportion_one_sided():
    """Test one-sided z-tests."""
    # Test "less"
    z_stat_less, p_value_less = z_test_proportion(1000, 480, 0.5, "less")
    assert p_value_less < 0.5

    # Test "greater"
    z_stat_greater, p_value_greater = z_test_proportion(1000, 480, 0.5, "greater")
    assert p_value_greater > 0.5


@pytest.mark.parametrize(
    "n,k,p0,match",
    [
        (0, 5, 0.5, "Sample size must be positive"),
        (-10, 5, 0.5, "Sample size must be positive"),
        (10, -1, 0.5, "Successes k must be in"),
        (10, 15, 0.5, "Successes k must be in"),
        (10, 5, 0.0, "Null proportion must be in"),
        (10, 5, 1.0, "Null proportion must be in"),
        (10, 5, 1.5, "Null proportion must be in"),
    ],
    ids=["n=0", "n<0", "k<0", "k>n", "p0=0", "p0=1", "p0>1"],
)
def test_z_test_invalid_inputs(n, k, p0, match):
    """Test z-test raises errors for invalid inputs."""
    with pytest.raises(ValueError, match=match):
        z_test_proportion(n, k, p0)


def test_z_test_invalid_sided():
    """Test z-test raises error for invalid sided argument."""
    with pytest.raises(ValueError, match="sided must be"):
        z_test_proportion(10, 5, 0.5, "invalid")


def test_z_test_zero_se():
    """Test z-test handles zero standard error (defensive coding for se == 0)."""
    # Use a targeted mock that only affects the SE calculation
    original_sqrt = __import__("math").sqrt

    def selective_mock_sqrt(x):
        # If x is the SE calculation result (p0 * (1-p0) / n)
        # For our test cases, this will be 0.25/100 = 0.0025 or similar small values
        if 0.0001 < x < 0.01:  # SE calculation range
            return 0.0  # Force se = 0
        else:
            return original_sqrt(x)  # Normal sqrt for other calls

    with patch(
        "src.utils.probability_values.math.sqrt", side_effect=selective_mock_sqrt
    ):
        # Test case 1: p_hat != p0, should return inf
        z_stat, p_value = z_test_proportion(100, 60, 0.5, "two")
        # p_hat = 0.6, p0 = 0.5, they're different, so z_stat should be inf
        assert z_stat == float("inf")

    with patch(
        "src.utils.probability_values.math.sqrt", side_effect=selective_mock_sqrt
    ):
        # Test case 2: p_hat == p0 with se == 0, should return 0.0
        # k/n = 50/100 = 0.5 = p0, so p_hat == p0
        z_stat, p_value = z_test_proportion(100, 50, 0.5, "two")
        # When se == 0 and p_hat == p0, z_stat should be 0.0
        assert z_stat == 0.0


# --- Test binomial exact test ---


def test_binomial_exact_test_one_sided():
    """Test one-sided binomial exact tests."""
    # Test "less"
    stat_less, p_value_less = binomial_exact_test(30, 15, 0.6, "less")
    assert p_value_less < 0.5

    # Test "greater"
    stat_greater, p_value_greater = binomial_exact_test(30, 25, 0.6, "greater")
    assert p_value_greater < 0.5


@pytest.mark.parametrize(
    "n,k,p0,match",
    [
        (0, 5, 0.5, "Sample size must be positive"),
        (10, -1, 0.5, "Successes k must be in"),
        (10, 15, 0.5, "Successes k must be in"),
        (10, 5, 0.0, "Null proportion must be in"),
    ],
    ids=["n=0", "k<0", "k>n", "p0=0"],
)
def test_binomial_exact_invalid_inputs(n, k, p0, match):
    """Test binomial exact test raises errors for invalid inputs."""
    with pytest.raises(ValueError, match=match):
        binomial_exact_test(n, k, p0)


def test_binomial_exact_invalid_sided():
    """Test binomial exact test raises error for invalid sided argument."""
    with pytest.raises(ValueError, match="sided must be"):
        binomial_exact_test(10, 5, 0.5, "invalid")


# --- Test chi-squared test ---


def test_chi2_goodness_of_fit_perfect():
    """Test chi-squared when observed equals expected."""
    observed = [20, 20, 20, 20, 20]
    expected = [20, 20, 20, 20, 20]

    chi2_stat, p_value = chi2_goodness_of_fit(list(observed), list(expected))

    assert chi2_stat == 0.0
    assert p_value > 0.99


@pytest.mark.parametrize(
    "observed,expected,match",
    [
        ([10, 20], [10, 20, 30], "same length"),
        ([10], [10], "at least 2 categories"),
        ([10, 20], [0, 20], "must be positive"),
        ([-5, 20], [10, 20], "must be non-negative"),
    ],
    ids=["length_mismatch", "too_few", "expected_zero", "observed_negative"],
)
def test_chi2_invalid_inputs(observed, expected, match):
    """Test chi-squared raises errors for invalid inputs."""
    with pytest.raises(ValueError, match=match):
        chi2_goodness_of_fit(observed, expected)


# --- Test t-test ---


def test_t_test_mean_basic():
    """Test one-sample t-test."""
    # Sample mean=105, std=12, n=25, testing against mu0=100
    t_stat, p_value = t_test_mean(105, 12, 25, 100, "two")

    assert t_stat > 0  # Positive because mean > mu0
    assert 0 < p_value < 1


def test_t_test_mean_one_sided():
    """Test one-sided t-tests."""
    # Test "less"
    t_stat_less, p_value_less = t_test_mean(95, 12, 25, 100, "less")
    assert p_value_less < 0.5

    # Test "greater"
    t_stat_greater, p_value_greater = t_test_mean(105, 12, 25, 100, "greater")
    assert p_value_greater < 0.5


@pytest.mark.parametrize(
    "mean,std,n,mu0,match",
    [
        (100, 10, 1, 100, "Sample size must be > 1"),
        (100, 10, 0, 100, "Sample size must be > 1"),
        (100, -5, 10, 100, "Standard deviation must be non-negative"),
    ],
    ids=["n=1", "n=0", "std<0"],
)
def test_t_test_invalid_inputs(mean, std, n, mu0, match):
    """Test t-test raises errors for invalid inputs."""
    with pytest.raises(ValueError, match=match):
        t_test_mean(mean, std, n, mu0)


def test_t_test_invalid_sided():
    """Test t-test raises error for invalid sided argument."""
    with pytest.raises(ValueError, match="sided must be"):
        t_test_mean(105, 12, 25, 100, "invalid")


def test_t_test_zero_std():
    """Test t-test handles zero standard deviation."""
    # When std=0 and mean==mu0, p-value should be 1.0
    t_stat, p_value = t_test_mean(100, 0, 10, 100, "two")
    assert t_stat == 0.0
    assert p_value == 1.0

    # When std=0 and mean!=mu0, p-value should be 0.0
    t_stat2, p_value2 = t_test_mean(105, 0, 10, 100, "two")
    assert t_stat2 == float("inf")
    assert p_value2 == 0.0


# --- Test argument validation ---


def test_validate_args_z_test_invalid_n():
    """Test validation rejects invalid n."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = ["pvalue", "--test", "z", "--n", "0", "--k", "5", "--p0", "0.5"]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_z_test_invalid_k():
    """Test validation rejects invalid k."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = ["pvalue", "--test", "z", "--n", "10", "--k", "15", "--p0", "0.5"]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_z_test_invalid_p0():
    """Test validation rejects invalid p0."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = ["pvalue", "--test", "z", "--n", "10", "--k", "5", "--p0", "1.5"]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


# def test_validate_args_t_test_valid():
#     """Test validation accepts valid t-test arguments."""
#     original_argv = sys.argv
#     try:
#         sys.argv = ["pvalue", "--test", "t", "--mean", "105", "--std", "12", "--n", "25", "--mu0", "100"]
#         args = parse_args()
#         assert validate_args(args) == 0
#     finally:
#         sys.argv = original_argv


def test_validate_args_t_test_missing():
    """Test validation rejects t-test with missing parameters."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = ["pvalue", "--test", "t", "--mean", "105", "--std", "12"]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_t_test_invalid_n():
    """Test validation rejects t-test with n <= 1."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "t",
            "--mean",
            "105",
            "--std",
            "12",
            "--n",
            "1",
            "--mu0",
            "100",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_t_test_invalid_std():
    """Test validation rejects negative std."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "t",
            "--mean",
            "105",
            "--std",
            "-12",
            "--n",
            "25",
            "--mu0",
            "100",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_chi2_missing():
    """Test validation rejects chi2 with missing parameters."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = ["pvalue", "--test", "chi2", "--observed", "18,22,20"]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_invalid_alpha():
    """Test validation rejects invalid alpha."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "10",
            "--k",
            "5",
            "--p0",
            "0.5",
            "--alpha",
            "1.5",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_sweep_invalid():
    """Test validation rejects invalid sweep-alpha."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "10",
            "--k",
            "5",
            "--p0",
            "0.5",
            "--sweep-alpha",
            "0.10",
            "0.01",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_sweep_invalid_values():
    """Test validation rejects out-of-range sweep-alpha values."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "10",
            "--k",
            "5",
            "--p0",
            "0.5",
            "--sweep-alpha",
            "0.01",
            "1.5",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_validate_args_invalid_step():
    """Test validation rejects invalid step."""
    original_argv = sys.argv
    original_stdout = sys.stdout
    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "10",
            "--k",
            "5",
            "--p0",
            "0.5",
            "--sweep-alpha",
            "0.01",
            "0.10",
            "--step",
            "-0.01",
        ]
        sys.stdout = io.StringIO()
        args = parse_args()
        result = validate_args(args)
        sys.stdout = original_stdout
        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


# --- Test main function ---


def test_main_binom_exact():
    """Test main() with binomial exact test."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "binom-exact",
            "--n",
            "30",
            "--k",
            "22",
            "--p0",
            "0.60",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 0
        assert "Binomial Exact Test" in output
        assert "p-value:" in output
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_t_test():
    """Test main() with t-test."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "t",
            "--mean",
            "105",
            "--std",
            "12",
            "--n",
            "25",
            "--mu0",
            "100",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 0
        assert "t-test" in output
        assert "p-value:" in output
        assert "Effect size:" in output
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_chi2():
    """Test main() with chi-squared test."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "chi2",
            "--observed",
            "18,22,20,15,25",
            "--expected",
            "20,20,20,20,20",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 0
        assert "Chi-squared" in output
        assert "p-value:" in output
        assert "df = 4" in output
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_one_sided_less():
    """Test main() with one-sided test (less)."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "1000",
            "--k",
            "480",
            "--p0",
            "0.5",
            "--sided",
            "less",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 0
        assert "one-sided (less)" in output
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_sweep_alpha():
    """Test main() with sweep-alpha mode."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "1000",
            "--k",
            "480",
            "--p0",
            "0.5",
            "--sweep-alpha",
            "0.01",
            "0.10",
            "--step",
            "0.03",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 0
        assert "Alpha Sweep" in output
        assert "Alpha" in output
        assert "Reject H0" in output
        # Should have multiple alpha values
        lines = output.split("\n")
        data_lines = [
            line for line in lines if line.strip() and line.strip()[0].isdigit()
        ]
        assert len(data_lines) >= 3
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_validation_error():
    """Test main() returns error code for invalid arguments."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = ["pvalue", "--test", "z", "--n", "1000"]  # Missing --k and --p0
        sys.stdout = io.StringIO()

        result = main()

        sys.stdout = original_stdout

        assert result == 2
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


def test_main_chi2_parsing_error():
    """Test main() handles chi2 parsing errors."""
    original_argv = sys.argv
    original_stdout = sys.stdout

    try:
        sys.argv = [
            "pvalue",
            "--test",
            "chi2",
            "--observed",
            "18,22",
            "--expected",
            "20,20,20",
        ]
        sys.stdout = io.StringIO()

        result = main()
        output = sys.stdout.getvalue()

        sys.stdout = original_stdout

        assert result == 2
        assert "Error:" in output
    finally:
        sys.argv = original_argv
        sys.stdout = original_stdout


# ---------------------------------------------------------------------------
# Oracle tests for the four kernels (#69)
#
# The suite above passes on the pre-#69 code: it asserts edge cases, shapes
# and monotonicity, never a value. That is why a t-test running on a normal
# kernel, a negative binomial p-value, and a chi-square tail 500x off all
# survived it.
# ---------------------------------------------------------------------------


class TestTTestAgainstScipy:
    """`t_test_mean` used `normal_cdf`, i.e. the df -> infinity limit."""

    @pytest.mark.parametrize("n", [3, 5, 10, 30, 100, 1000])
    @pytest.mark.parametrize("sided", ["two", "less", "greater"])
    def test_matches_scipy_t_distribution(self, n, sided):
        scipy_stats = pytest.importorskip("scipy.stats")
        mean, std, mu0 = 12.5, 2.0, 11.0

        t_stat, p = t_test_mean(mean, std, n, mu0, sided)

        df = n - 1
        if sided == "two":
            expected = 2 * scipy_stats.t.sf(abs(t_stat), df)
        elif sided == "greater":
            expected = scipy_stats.t.sf(t_stat, df)
        else:
            expected = scipy_stats.t.cdf(t_stat, df)
        assert p == pytest.approx(expected, rel=1e-10)

    def test_is_not_the_normal_approximation(self):
        """A normal kernel understates the p-value at every finite df."""
        scipy_stats = pytest.importorskip("scipy.stats")
        t_stat, p = t_test_mean(12.5, 2.0, 5, 10.26, "two")

        normal_answer = 2 * scipy_stats.norm.sf(abs(t_stat))
        assert p > normal_answer
        # At n = 5 the old code was 81% low; nothing within 10% can be normal.
        assert abs(p - normal_answer) / p > 0.10

    def test_small_samples_are_the_worst_case(self):
        """Error from using a normal kernel grows as n shrinks."""
        scipy_stats = pytest.importorskip("scipy.stats")
        for n in (5, 10, 30, 100):
            t_stat, p = t_test_mean(12.5, 2.0, n, 11.0, "two")
            assert p == pytest.approx(
                2 * scipy_stats.t.sf(abs(t_stat), n - 1), rel=1e-10
            )

    def test_zero_variance_edges_are_unchanged(self):
        assert t_test_mean(5.0, 0.0, 10, 5.0, "two") == (0.0, 1.0)
        t_stat, p = t_test_mean(5.0, 0.0, 10, 4.0, "two")
        assert t_stat == float("inf") and p == 0.0

    def test_df_reaches_the_cli(self, capsys):
        """The p-value depends on df, so the output states it."""
        main_args = [
            "pvalue",
            "--test",
            "t",
            "--n",
            "12",
            "--mean",
            "12.5",
            "--std",
            "2.0",
            "--mu0",
            "11.0",
        ]
        with patch.object(sys, "argv", main_args):
            main()
        assert "df = 11" in capsys.readouterr().out


class TestBinomialExactAgainstScipy:
    """Both tails of an *exact* test must be exact."""

    @pytest.mark.parametrize(
        "n,k", [(20, 18), (100, 90), (200, 180), (500, 450), (50, 25), (30, 5)]
    )
    @pytest.mark.parametrize("sided", ["two", "less", "greater"])
    def test_matches_scipy_binomtest(self, n, k, sided):
        scipy_stats = pytest.importorskip("scipy.stats")
        alternative = {"two": "two-sided", "less": "less", "greater": "greater"}[sided]

        _, p = binomial_exact_test(n, k, 0.5, sided)
        expected = scipy_stats.binomtest(k, n, 0.5, alternative=alternative).pvalue

        assert p == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize(
        "n,k,sided",
        [
            (200, 180, "greater"),
            (500, 450, "greater"),
            (100, 90, "greater"),
            (200, 180, "two"),
            (500, 450, "two"),
        ],
    )
    def test_p_value_is_a_probability(self, n, k, sided):
        """`1 - cdf` returned -7.5e-14 here; a negative p read as significant."""
        _, p = binomial_exact_test(n, k, 0.5, sided)
        assert 0.0 <= p <= 1.0
        assert p > 0.0

    def test_two_sided_tolerance_is_relative(self):
        """An absolute 1e-10 slack swept in every outcome below it.

        At n = 500, k = 450 the observed outcome has probability 7.1e-82, so
        an absolute tolerance admitted the whole moderate tail and reported
        3.9e-10 against a true 1.6e-81 -- 71 orders of magnitude high.
        """
        scipy_stats = pytest.importorskip("scipy.stats")
        _, p = binomial_exact_test(500, 450, 0.5, "two")
        assert p == pytest.approx(
            scipy_stats.binomtest(450, 500, 0.5, alternative="two-sided").pvalue,
            rel=1e-9,
        )
        assert p < 1e-80

    def test_two_sided_still_includes_ties(self):
        """A symmetric case: both tails have equal-probability outcomes."""
        scipy_stats = pytest.importorskip("scipy.stats")
        for n, k in ((10, 8), (20, 15), (7, 6)):
            _, p = binomial_exact_test(n, k, 0.5, "two")
            assert p == pytest.approx(
                scipy_stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue,
                rel=1e-12,
            )

    def test_upper_tail_helper_edges(self):
        assert binomial_sf_ge(10, 0, 0.5) == 1.0
        assert binomial_sf_ge(10, 11, 0.5) == 0.0
        assert binomial_sf_ge(10, 1, 0.5) == pytest.approx(1 - 0.5**10, rel=1e-15)

    def test_tails_sum_to_one_plus_the_point_mass(self):
        for n, k in ((50, 30), (200, 180), (17, 9)):
            lower = binomial_cdf_le(n, k, 0.3)
            upper = binomial_sf_ge(n, k, 0.3)
            point = binomial_pmf(n, k, 0.3)
            assert lower + upper - point == pytest.approx(1.0, abs=1e-12)


class TestChiSquareAgainstScipy:
    """Wilson-Hilferty was replaced by the exact regularized gamma."""

    @pytest.mark.parametrize(
        "observed,expected",
        [
            ([20.0, 30.0, 25.0, 25.0], [25.0, 25.0, 25.0, 25.0]),
            ([10.0, 10.0, 80.0], [100 / 3] * 3),
            ([50.0, 50.0], [40.0, 60.0]),
            ([5.0, 8.0, 9.0, 8.0, 10.0, 20.0], [10.0] * 6),
        ],
    )
    def test_matches_scipy_chisquare(self, observed, expected):
        scipy_stats = pytest.importorskip("scipy.stats")
        stat, p = chi2_goodness_of_fit(observed, expected)
        ref = scipy_stats.chisquare(observed, expected)

        assert stat == pytest.approx(ref.statistic, rel=1e-12)
        assert p == pytest.approx(ref.pvalue, rel=1e-10)

    @pytest.mark.parametrize("x,df", [(10, 3), (20, 3), (40, 3), (79, 3), (100, 3)])
    def test_far_tail_keeps_relative_accuracy(self, x, df):
        """Wilson-Hilferty was 30% off at x=20, 4x at x=40, 500x at x=79."""
        scipy_stats = pytest.importorskip("scipy.stats")
        from src.utils.chi_squared import chi2_sf

        assert chi2_sf(x, df) == pytest.approx(scipy_stats.chi2.sf(x, df), rel=1e-12)

    def test_an_extreme_table_does_not_collapse(self):
        """df=3, chi2=100 returned exactly 0.0 before."""
        scipy_stats = pytest.importorskip("scipy.stats")
        observed = [0.0, 0.0, 0.0, 100.0]
        expected = [25.0, 25.0, 25.0, 25.0]
        stat, p = chi2_goodness_of_fit(observed, expected)

        assert p > 0.0
        assert p == pytest.approx(
            scipy_stats.chi2.sf(stat, len(observed) - 1), rel=1e-10
        )


class TestZTestAgainstScipy:
    """`2 * (1 - normal_cdf(|z|))` collapsed from about z = 8.3."""

    @pytest.mark.parametrize(
        "n,k", [(100, 60), (1000, 600), (2000, 1200), (5000, 3000), (50, 20)]
    )
    @pytest.mark.parametrize("sided", ["two", "less", "greater"])
    def test_matches_scipy(self, n, k, sided):
        scipy_stats = pytest.importorskip("scipy.stats")
        z, p = z_test_proportion(n, k, 0.5, sided)

        if sided == "two":
            expected = 2 * scipy_stats.norm.sf(abs(z))
        elif sided == "greater":
            expected = scipy_stats.norm.sf(z)
        else:
            expected = scipy_stats.norm.cdf(z)
        assert p == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("n,k", [(2000, 1200), (5000, 3000), (10000, 6000)])
    def test_far_tail_does_not_collapse(self, n, k):
        _, p = z_test_proportion(n, k, 0.5, "two")
        assert p > 0.0

    def test_lower_tail_does_not_collapse_either(self):
        """`normal_cdf` was `0.5 * (1 + erf(z / sqrt(2)))`.

        `erf` reaches -1.0 exactly in double precision around z = -8.3, so
        adding 1 gave exactly 0.0 from there down -- the lower tail was dead
        well inside the range a `--sided less` test reaches. The erfc form
        carries it to the floor of the double range instead.
        """
        scipy_stats = pytest.importorskip("scipy.stats")
        for z in (-9.0, -20.0, -30.0, -36.0):
            assert normal_cdf(z) == pytest.approx(scipy_stats.norm.cdf(z), rel=1e-12)
            assert normal_cdf(z) > 0.0

        # Where the old form had already failed: true value 1.13e-19.
        assert normal_cdf(-9.0) == pytest.approx(1.1286e-19, rel=1e-4)
        assert 0.5 * (1.0 + math.erf(-9.0 / math.sqrt(2.0))) == 0.0

    @pytest.mark.parametrize("z", [0.0, 1.0, -1.0, 8.0, 20.0, -8.0])
    def test_normal_sf_matches_scipy(self, z):
        scipy_stats = pytest.importorskip("scipy.stats")
        assert normal_sf(z) == pytest.approx(scipy_stats.norm.sf(z), rel=1e-12)

    def test_normal_sf_and_cdf_are_complementary(self):
        for z in (-2.0, 0.0, 0.5, 3.0):
            assert normal_sf(z) + normal_cdf(z) == pytest.approx(1.0, abs=1e-15)

    def test_two_sided_never_exceeds_one(self):
        for n, k in ((100, 50), (1000, 500), (7, 3)):
            _, p = z_test_proportion(n, k, 0.5, "two")
            assert p <= 1.0


class TestEveryPValueIsAProbability:
    """#69 asks for a blanket check that no p-value escapes [0, 1]."""

    def test_across_all_four_tests_and_sidedness(self):
        for sided in ("two", "less", "greater"):
            for n, k in ((10, 1), (10, 9), (200, 180), (500, 450), (1000, 500)):
                for fn in (z_test_proportion, binomial_exact_test):
                    _, p = fn(n, k, 0.5, sided)
                    assert 0.0 <= p <= 1.0, (fn.__name__, n, k, sided, p)
            for n in (3, 10, 100):
                _, p = t_test_mean(12.5, 2.0, n, 11.0, sided)
                assert 0.0 <= p <= 1.0, ("t_test_mean", n, sided, p)


class TestPValueFormatting:
    """Corrected tails still have to survive being printed."""

    def test_values_that_would_round_to_zero_switch_to_scientific(self):
        assert format_p_value(4.9e-07, 6) == "4.900000e-07"
        assert format_p_value(1.1e-33, 6) == "1.100000e-33"

    def test_ordinary_values_stay_fixed_point(self):
        assert format_p_value(0.0334, 6) == "0.033400"
        assert format_p_value(1.0, 4) == "1.0000"

    def test_below_double_precision_shows_a_bound(self):
        assert format_p_value(0.0, 6) == "<2e-308"

    def test_significant_result_prints_a_legible_p_value(self, capsys):
        """Fixed point printed every one of these as 0.000000."""
        argv = [
            "pvalue",
            "--test",
            "binom-exact",
            "--n",
            "200",
            "--k",
            "180",
            "--p0",
            "0.5",
            "--sided",
            "greater",
        ]
        with patch.object(sys, "argv", argv):
            main()
        out = capsys.readouterr().out
        p_line = next(line for line in out.splitlines() if line.startswith("p-value:"))

        assert "0.000000" not in p_line
        assert "-0." not in p_line  # the old output was "-0.0000"
        assert "e-33" in p_line
        assert "Reject H₀" in out

    def test_sweep_mode_uses_the_same_formatter(self, capsys):
        argv = [
            "pvalue",
            "--test",
            "z",
            "--n",
            "5000",
            "--k",
            "3000",
            "--p0",
            "0.5",
            "--sweep-alpha",
            "0.01",
            "0.05",
            "--step",
            "0.02",
        ]
        with patch.object(sys, "argv", argv):
            main()
        p_line = next(
            line
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("p-value:")
        )
        assert "0.000000" not in p_line
        assert "e-" in p_line
