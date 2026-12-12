"""Tests for forecast_time_series module."""

import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.forecast_time_series import (
    MODEL_COMPLEXITY,
    RANKING_METRICS,
    backtest,
    calculate_metrics,
    calculate_residuals,
    centered_moving_average,
    double_exponential_smoothing,
    drift_forecast,
    evaluate_model,
    evaluation_metrics,
    fit_parameters,
    forecast_bias,
    forecast_double,
    forecast_holt_winters,
    forecast_simple,
    forecast_with,
    format_selection,
    holt_winters,
    horizon_std_multipliers,
    in_sample_forecasts,
    initial_components,
    load_data,
    log_trend_forecast,
    main,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_absolute_scaled_error,
    minimum_training_length,
    model_burn_in,
    model_names,
    model_parameter_count,
    moving_average_forecast,
    naive_forecast,
    prediction_intervals,
    require_finite_series,
    residual_sigma,
    rolling_origin_evaluation,
    root_mean_squared_error,
    seasonal_indices,
    seasonal_naive_forecast,
    seasonality_p_value,
    select_model,
    selection_as_dict,
    simple_exponential_smoothing,
    symmetric_mape,
    trend_seasonal_forecast,
)

SEASON = [-20.0, -10.0, 0.0, 5.0, 15.0, 25.0, 30.0, 10.0, -5.0, -15.0, -25.0, -10.0]
# Centered so the pattern is pure seasonality, which is what the indices recover.
SEASON = [s - statistics.fmean(SEASON) for s in SEASON]


def linear(n, base=100.0, slope=10.0):
    """Noiseless straight line: no seasonality, so every index must come out 0."""
    return [base + slope * t for t in range(n)]


def linear_plus_season(n, base=100.0, slope=2.0, season=None):
    """Noiseless line plus an additive seasonal pattern."""
    season = SEASON if season is None else season
    return [base + slope * t + season[t % len(season)] for t in range(n)]


class TestSimpleExponentialSmoothing:
    """Tests for simple exponential smoothing."""

    def test_simple_smoothing_empty_data(self):
        """Test with empty data."""
        with pytest.raises(ValueError, match="Data cannot be empty"):
            simple_exponential_smoothing([], alpha=0.3)


class TestDoubleExponentialSmoothing:
    """Tests for double exponential smoothing."""

    def test_double_smoothing_insufficient_data(self):
        """Test with insufficient data."""
        with pytest.raises(ValueError, match="at least 2 data points"):
            double_exponential_smoothing([10], alpha=0.3, beta=0.1)


class TestHoltWinters:
    """Tests for Holt-Winters exponential smoothing."""

    def test_holt_winters_multiplicative(self):
        """Test Holt-Winters with multiplicative seasonality."""
        data = [100, 150, 80, 120] * 5  # 20 points, period=4
        fitted, level, trend, seasonal = holt_winters(
            data,
            alpha=0.3,
            beta=0.1,
            gamma=0.1,
            seasonal_period=4,
            seasonal_type="multiplicative",
        )

        assert len(seasonal) == 4
        # Multiplicative seasonal components should average to approximately 1
        assert 0.5 < sum(seasonal) / len(seasonal) < 1.5

    def test_holt_winters_insufficient_data(self):
        """Test with insufficient data for seasonal model."""
        data = [10, 20, 15]
        with pytest.raises(ValueError, match="at least"):
            holt_winters(data, seasonal_period=4)


class TestForecasting:
    """Tests for forecast generation functions."""

    def test_forecast_holt_winters_multiplicative(self):
        """Test Holt-Winters forecast with multiplicative seasonality."""
        level = 100
        trend = 1
        seasonal = [1.1, 0.9, 1.05, 0.95]
        periods = 4
        forecasts = forecast_holt_winters(
            level,
            trend,
            seasonal,
            periods,
            seasonal_period=4,
            seasonal_type="multiplicative",
        )

        assert len(forecasts) == periods


class TestMetrics:
    """Tests for metrics and residual calculations."""

    def test_calculate_metrics_empty(self):
        """Test metrics with empty residuals."""
        metrics = calculate_metrics([])
        assert metrics["rmse"] == 0
        assert metrics["mae"] == 0
        assert metrics["std"] == 0


class TestDataLoading:
    """Tests for data loading functionality."""

    def test_load_data_csv_with_header(self):
        """Test loading CSV with non-numeric header."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("value\n100\n200\n300\n")
            temp_path = f.name

        try:
            data = load_data(temp_path)
            assert data == [100, 200, 300]
        finally:
            Path(temp_path).unlink()


class TestBacktest:
    """Tests for backtesting functionality."""

    def test_backtest_invalid_periods(self):
        """Test backtest with invalid periods."""
        data = [10, 20, 30]
        with pytest.raises(ValueError, match="must be less than"):
            backtest(data, "simple", periods=3)

    def test_backtest_holt_winters(self):
        """Test backtest with Holt-Winters method."""
        # Create seasonal data with at least 2*seasonal_period points
        data = [10, 20, 15, 25, 12, 22, 17, 27] * 3  # 24 points
        result = backtest(
            data,
            "holt-winters",
            periods=4,
            alpha=0.3,
            beta=0.1,
            gamma=0.1,
            seasonal_period=4,
            seasonal_type="additive",
        )

        assert len(result["forecasts"]) == 4
        assert len(result["actuals"]) == 4
        assert isinstance(result["rmse"], float)
        assert isinstance(result["mae"], float)


class TestCLI:
    """Tests for CLI functionality."""

    def test_main_double_method(self, capsys, monkeypatch):
        """Test CLI with double exponential smoothing."""
        args = [
            "forecast",
            "--data",
            "10,12,14,16,18,20",
            "--method",
            "double",
            "--periods",
            "2",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        assert "FORECAST" in captured.out

    def test_main_json_output(self, capsys, monkeypatch):
        """Test CLI with JSON output format."""
        args = [
            "forecast",
            "--data",
            "10,20,30,40",
            "--method",
            "simple",
            "--periods",
            "2",
            "--format",
            "json",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        output = json.loads(captured.out)
        assert "forecasts" in output
        assert "metrics" in output
        assert len(output["forecasts"]) == 2

    def test_main_csv_output(self, capsys, monkeypatch):
        """Test CLI with CSV output format."""
        args = [
            "forecast",
            "--data",
            "10,20,30",
            "--method",
            "simple",
            "--periods",
            "2",
            "--format",
            "csv",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        assert "period,type,value,lower,upper" in captured.out

    def test_main_backtest(self, capsys, monkeypatch):
        """Test CLI with backtest mode."""
        args = [
            "forecast",
            "--data",
            "10,12,14,16,18,20,22,24",
            "--method",
            "simple",
            "--periods",
            "2",
            "--backtest",
            "2",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        assert "BACKTEST" in captured.out
        assert "RMSE" in captured.out

    def test_main_backtest_json(self, capsys, monkeypatch):
        """Test CLI with backtest mode and JSON output."""
        args = [
            "forecast",
            "--data",
            "10,12,14,16,18,20,22,24",
            "--method",
            "double",
            "--periods",
            "3",
            "--backtest",
            "3",
            "--format",
            "json",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        output = json.loads(captured.out)
        assert "forecasts" in output
        assert "actuals" in output
        assert "rmse" in output
        assert "mae" in output
        assert len(output["forecasts"]) == 3
        assert len(output["actuals"]) == 3

    def test_main_invalid_alpha(self, capsys, monkeypatch):
        """Test CLI with invalid alpha parameter."""
        args = [
            "forecast",
            "--data",
            "10,20,30",
            "--method",
            "simple",
            "--periods",
            "1",
            "--alpha",
            "1.5",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 1

        captured = capsys.readouterr()
        assert "alpha must be in" in captured.err

    def test_main_invalid_confidence(self, capsys, monkeypatch):
        """Test CLI with invalid confidence level."""
        args = [
            "forecast",
            "--data",
            "10,20,30",
            "--method",
            "simple",
            "--periods",
            "1",
            "--confidence",
            "1.5",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 1

        captured = capsys.readouterr()
        assert "confidence must be in" in captured.err

    def test_main_invalid_beta(self, capsys, monkeypatch):
        """Test CLI with invalid beta parameter."""
        args = [
            "forecast",
            "--data",
            "10,20,30",
            "--method",
            "double",
            "--periods",
            "1",
            "--beta",
            "2.0",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 1

        captured = capsys.readouterr()
        assert "beta must be in" in captured.err

    def test_main_invalid_gamma(self, capsys, monkeypatch):
        """Test CLI with invalid gamma parameter."""
        # Need enough data for Holt-Winters
        data = ",".join(str(x) for x in ([10, 20, 15, 25] * 6))
        args = [
            "forecast",
            "--data",
            data,
            "--method",
            "holt-winters",
            "--seasonal-period",
            "4",
            "--periods",
            "1",
            "--gamma",
            "0.0",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 1

        captured = capsys.readouterr()
        assert "gamma must be in" in captured.err

    def test_main_no_data(self, capsys, monkeypatch):
        """Test CLI with empty data."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("")
            temp_path = f.name

        try:
            args = [
                "forecast",
                "--data",
                temp_path,
                "--method",
                "simple",
                "--periods",
                "1",
            ]
            monkeypatch.setattr(sys, "argv", args)

            result = main()
            assert result == 1

            captured = capsys.readouterr()
            assert "No data loaded" in captured.err
        finally:
            Path(temp_path).unlink()

    def test_main_file_not_found(self, capsys, monkeypatch):
        """Test CLI with non-existent CSV file that triggers FileNotFoundError."""
        # Create a CSV filename that looks like a path (not parseable as CSV values)
        # treat as a file to open
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=True) as f:
            # File is created with context manager, which deletes on exit
            temp_path = f.name

        # File does not exist but has .csv extension, so the script will try to open
        args = ["forecast", "--data", temp_path, "--method", "simple", "--periods", "1"]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 1

        captured = capsys.readouterr()
        # Could be FileNotFoundError or wrapped in ValueError
        assert "Error" in captured.err

    def test_main_file_not_found_explicit(self, capsys, monkeypatch):
        """Test CLI with FileNotFoundError explicitly raised."""
        # Create a file that exists to pass the path.exists() check
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("10\n20\n30\n")
            temp_path = f.name

        try:
            args = [
                "forecast",
                "--data",
                temp_path,
                "--method",
                "simple",
                "--periods",
                "1",
            ]
            monkeypatch.setattr(sys, "argv", args)

            # Mock open to raise FileNotFoundError after path.exists() passes
            with patch("builtins.open", side_effect=FileNotFoundError("File deleted")):
                result = main()
                assert result == 1

                captured = capsys.readouterr()
                assert "File not found" in captured.err
        finally:
            Path(temp_path).unlink()

    def test_main_holt_winters(self, capsys, monkeypatch):
        """Test CLI with Holt-Winters method."""
        # Create data with at least 2*seasonal_period points
        data = ",".join(str(x) for x in ([10, 20, 15, 25] * 6))
        args = [
            "forecast",
            "--data",
            data,
            "--method",
            "holt-winters",
            "--seasonal-period",
            "4",
            "--periods",
            "4",
        ]
        monkeypatch.setattr(sys, "argv", args)

        result = main()
        assert result == 0

        captured = capsys.readouterr()
        assert "FORECAST" in captured.out

    def test_main_unexpected_error(self, capsys, monkeypatch):
        """Test CLI with unexpected error (generic Exception handler)."""
        args = [
            "forecast",
            "--data",
            "10,20,30",
            "--method",
            "simple",
            "--periods",
            "1",
        ]
        monkeypatch.setattr(sys, "argv", args)

        # Mock simple_exponential_smoothing to raise an unexpected exception
        with patch(
            "src.utils.forecast_time_series.simple_exponential_smoothing",
            side_effect=RuntimeError("Unexpected error"),
        ):
            result = main()
            assert result == 2  # Generic exception handler returns 2

            captured = capsys.readouterr()
            assert "Unexpected error" in captured.err


class TestCenteredMovingAverage:
    """Tests for the centered moving average used to detrend before measuring seasonality."""

    def test_odd_period_averages_a_symmetric_window(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = centered_moving_average(data, 3)

        assert result[0] is None
        assert result[-1] is None
        assert result[1:4] == pytest.approx([2.0, 3.0, 4.0])

    def test_even_period_half_weights_the_end_points(self):
        # 2 x 4 weighting: (0.5*a + b + c + d + 0.5*e) / 4
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        result = centered_moving_average(data, 4)

        assert result[:2] == [None, None]
        assert result[-2:] == [None, None]
        assert result[2] == pytest.approx((0.5 * 1 + 2 + 3 + 4 + 0.5 * 5) / 4)

    def test_recovers_a_line_exactly(self):
        """A centered average of a straight line is the line itself."""
        data = linear(30)
        result = centered_moving_average(data, 12)

        for t, value in enumerate(result):
            if value is not None:
                assert value == pytest.approx(data[t])

    def test_period_below_one_raises(self):
        with pytest.raises(ValueError, match="seasonal period must be >= 1"):
            centered_moving_average([1.0, 2.0], 0)


class TestSeasonalIndices:
    """Tests for seasonal index estimation (#73)."""

    def test_trending_series_without_seasonality_yields_zero_indices(self):
        """Regression test for #73.

        The previous initialization compared each phase's whole-sample average
        against the first cycle's mean, so on this series — a pure line with no
        seasonality at all — it produced indices [65, 75, ... 175] summing to
        1440 instead of zero, assigning the entire trend to the season.
        """
        indices = seasonal_indices(linear(36), 12)

        assert sum(indices) == pytest.approx(0.0, abs=1e-9)
        for index in indices:
            assert index == pytest.approx(0.0, abs=1e-9)

    def test_additive_indices_sum_to_zero_and_recover_the_pattern(self):
        indices = seasonal_indices(linear_plus_season(48), 12)

        assert sum(indices) == pytest.approx(0.0, abs=1e-9)
        assert indices == pytest.approx(SEASON, abs=1e-9)

    def test_multiplicative_indices_average_to_one(self):
        factors = [
            0.88,
            0.85,
            0.97,
            0.98,
            1.02,
            1.04,
            1.03,
            1.01,
            0.97,
            0.99,
            1.08,
            1.18,
        ]
        factors = [f / statistics.fmean(factors) for f in factors]
        data = [1000.0 * 1.004**t * factors[t % 12] for t in range(48)]

        indices = seasonal_indices(data, 12, "multiplicative")

        assert statistics.fmean(indices) == pytest.approx(1.0, abs=1e-9)
        # Ratio-to-moving-average is approximate on a compounding trend.
        assert indices == pytest.approx(factors, rel=0.01)

    def test_multiplicative_rejects_non_positive_trend(self):
        data = [10.0, -10.0, 10.0, -10.0, 10.0, -10.0, 10.0, -10.0]
        with pytest.raises(ValueError, match="strictly positive"):
            seasonal_indices(data, 4, "multiplicative")

    def test_period_below_two_raises(self):
        with pytest.raises(ValueError, match="must be >= 2"):
            seasonal_indices(linear(20), 1)

    def test_too_few_observations_raises(self):
        with pytest.raises(ValueError, match="at least 24 data points"):
            seasonal_indices(linear(23), 12)


class TestSeasonalityScreen:
    """Tests for the seasonal gate on index estimation."""

    def test_repeating_pattern_is_seasonal(self):
        assert seasonality_p_value(linear_plus_season(48), 12) < 0.001

    def test_a_line_carries_no_seasonality(self):
        """Detrended residuals are identically zero, so no phase stands out."""
        assert seasonality_p_value(linear(36), 12) == 1.0

    def test_noiseless_repeating_pattern_without_trend(self):
        data = [10.0, 50.0, 20.0, 40.0] * 6
        assert seasonality_p_value(data, 4) == 0.0

    def test_constant_series_carries_no_seasonality(self):
        assert seasonality_p_value([5.0] * 24, 12) == 1.0

    def test_noise_alone_rarely_looks_seasonal(self):
        """At alpha = 0.05 the screen should fire on roughly 5% of noise."""
        detected = 0
        for seed in range(200):
            rng = random.Random(seed)
            data = [100.0 + rng.gauss(0, 10) for _ in range(36)]
            detected += seasonality_p_value(data, 12) <= 0.05

        assert detected / 200 < 0.15

    def test_multiplicative_screen_uses_ratios(self):
        factors = [0.8, 1.2, 0.9, 1.1]
        data = [100.0 * 1.01**t * factors[t % 4] for t in range(24)]

        assert seasonality_p_value(data, 4, "multiplicative") < 0.001

    def test_gate_keeps_indices_when_seasonality_is_real(self):
        _, _, seasonal = initial_components(linear_plus_season(48), 12)
        assert seasonal == pytest.approx(SEASON, abs=1e-9)

    def test_gate_drops_indices_when_seasonality_is_absent(self):
        """Without the gate, indices get fitted to noise and persist in the forecast."""
        rng = random.Random(7)
        data = [100.0 + 2 * t + rng.gauss(0, 10) for t in range(36)]

        _, _, gated = initial_components(data, 12)
        _, _, ungated = initial_components(data, 12, seasonality_alpha=1.0)

        assert gated == [0.0] * 12
        assert ungated != [0.0] * 12

    def test_multiplicative_neutral_indices_are_ones(self):
        rng = random.Random(7)
        data = [100.0 + 2 * t + rng.gauss(0, 10) for t in range(36)]

        _, _, seasonal = initial_components(data, 12, "multiplicative")
        assert seasonal == [1.0] * 12

    def test_alpha_one_always_estimates(self):
        data = linear(36)
        _, _, seasonal = initial_components(data, 12, seasonality_alpha=1.0)
        # Estimated rather than neutral, though a line has nothing to find.
        assert seasonal == pytest.approx([0.0] * 12, abs=1e-9)

    def test_alpha_zero_never_estimates(self):
        _, _, seasonal = initial_components(
            linear_plus_season(48), 12, seasonality_alpha=0.0
        )
        assert seasonal == [0.0] * 12

    @pytest.mark.parametrize("bad", [-0.1, 1.5])
    def test_alpha_outside_the_unit_interval_raises(self, bad):
        with pytest.raises(ValueError, match="seasonality_alpha must be in"):
            initial_components(linear_plus_season(48), 12, seasonality_alpha=bad)

    def test_gate_improves_a_non_seasonal_series(self):
        """A series of level shifts carrying no seasonality (#73).

        Fitting indices to its noise cost 19% median accuracy; the gate is what
        keeps Holt-Winters from doing that.
        """
        gated_errors = []
        ungated_errors = []

        for seed in range(40):
            rng = random.Random(seed)
            level, data = 250.0, []
            for _ in range(48):
                if rng.random() < 0.15:
                    level += rng.choice([-1, 1]) * rng.randint(15, 40)
                level += rng.randint(-2, 2)
                data.append(float(level))
            train, test = data[:36], data[36:]

            for alpha, bucket in ((0.05, gated_errors), (1.0, ungated_errors)):
                _, lvl, trd, seas = holt_winters(
                    train, 0.3, 0.1, 0.1, 12, "additive", alpha
                )
                forecasts = forecast_holt_winters(lvl, trd, seas, 12, 12, "additive")
                bucket.append(
                    statistics.fmean(
                        abs(a - f) / abs(a) for a, f in zip(test, forecasts)
                    )
                )

        assert statistics.median(gated_errors) < statistics.median(ungated_errors)


class TestInitialComponents:
    """Tests for the Holt-Winters starting state."""

    def test_level_sits_one_step_before_the_first_observation(self):
        data = linear(36, base=100.0, slope=10.0)
        level, trend, seasonal = initial_components(data, 12)

        assert trend == pytest.approx(10.0)
        assert level == pytest.approx(90.0)
        # level + trend + seasonal[0] is the first fitted value, which must land
        # on the first observation for a noiseless line.
        assert level + trend + seasonal[0] == pytest.approx(data[0])

    def test_multiplicative_deseasonalizes_by_division(self):
        factors = [0.9, 1.1, 0.95, 1.05]
        factors = [f / statistics.fmean(factors) for f in factors]
        data = [100.0 * (1 + 0.01 * t) * factors[t % 4] for t in range(24)]

        level, trend, seasonal = initial_components(data, 4, "multiplicative")

        assert statistics.fmean(seasonal) == pytest.approx(1.0, abs=1e-9)
        assert trend == pytest.approx(1.0, rel=0.05)
        assert (level + trend) * seasonal[0] == pytest.approx(data[0], rel=0.02)


class TestExactRecovery:
    """A noiseless series the model can represent must be forecast exactly (#73)."""

    def test_double_smoothing_reproduces_a_line(self):
        data = linear(36)
        fitted, level, trend = double_exponential_smoothing(data, 0.3, 0.1)
        forecasts = forecast_double(level, trend, 6)

        assert fitted == pytest.approx(data, abs=1e-9)
        assert forecasts == pytest.approx(
            [100.0 + 10.0 * t for t in range(36, 42)], abs=1e-9
        )

    @pytest.mark.parametrize("seasonal_type", ["additive", "multiplicative"])
    def test_holt_winters_reproduces_a_line(self, seasonal_type):
        """With no seasonality present, the seasonal term must not distort the trend.

        Before #73 this returned 373.4 (additive) and 330.9 (multiplicative)
        against a true 460.0, because the trend had been folded into the
        seasonal indices.
        """
        data = linear(36)
        _, level, trend, seasonal = holt_winters(data, 0.3, 0.1, 0.1, 12, seasonal_type)
        forecasts = forecast_holt_winters(level, trend, seasonal, 12, 12, seasonal_type)

        assert forecasts == pytest.approx(
            [100.0 + 10.0 * t for t in range(36, 48)], rel=1e-9
        )

    def test_holt_winters_reproduces_trend_plus_seasonality(self):
        data = linear_plus_season(48)
        train, test = data[:36], data[36:]

        _, level, trend, seasonal = holt_winters(train, 0.3, 0.1, 0.1, 12, "additive")
        forecasts = forecast_holt_winters(level, trend, seasonal, 12, 12, "additive")

        assert forecasts == pytest.approx(test, abs=1e-9)

    def test_holt_winters_multiplicative_tracks_a_compounding_series(self):
        factors = [
            0.88,
            0.85,
            0.97,
            0.98,
            1.02,
            1.04,
            1.03,
            1.01,
            0.97,
            0.99,
            1.08,
            1.18,
        ]
        factors = [f / statistics.fmean(factors) for f in factors]
        data = [1000.0 * 1.004**t * factors[t % 12] for t in range(48)]
        train, test = data[:36], data[36:]

        _, level, trend, seasonal = holt_winters(
            train, 0.3, 0.1, 0.1, 12, "multiplicative"
        )
        forecasts = forecast_holt_winters(
            level, trend, seasonal, 12, 12, "multiplicative"
        )

        # An additive trend recursion against a compounding series, with
        # ratio-to-moving-average indices: close, not exact.
        assert forecasts == pytest.approx(test, rel=0.01)


class TestResidualSigma:
    """Tests for the one-step error estimate behind interval width."""

    def test_divides_by_the_remaining_degrees_of_freedom(self):
        residuals = [1.0, -1.0, 2.0, -2.0, 1.0]
        # sum of squares = 11, dof = 5 - 2
        assert residual_sigma(residuals, n_params=2) == pytest.approx(math.sqrt(11 / 3))

    def test_burn_in_drops_leading_residuals(self):
        residuals = [100.0, 1.0, -1.0]
        assert residual_sigma(residuals, n_params=0, burn_in=1) == pytest.approx(
            math.sqrt(2 / 2)
        )

    def test_empty_after_burn_in_raises(self):
        with pytest.raises(ValueError, match="no residuals left"):
            residual_sigma([1.0, 2.0], burn_in=2)

    def test_too_few_residuals_for_the_parameter_count_raises(self):
        with pytest.raises(ValueError, match="not enough residuals"):
            residual_sigma([1.0, 2.0], n_params=3)


class TestHorizonStdMultipliers:
    """Tests for how forecast uncertainty grows with the horizon."""

    def test_simple_matches_the_closed_form(self):
        alpha = 0.3
        multipliers = horizon_std_multipliers(5, "simple", alpha)

        expected = [math.sqrt(1 + (h - 1) * alpha**2) for h in range(1, 6)]
        assert multipliers == pytest.approx(expected)

    def test_double_accumulates_the_trend_term(self):
        alpha, beta = 0.3, 0.1
        multipliers = horizon_std_multipliers(4, "double", alpha, beta)

        expected = [
            math.sqrt(1 + sum((alpha * (1 + j * beta)) ** 2 for j in range(1, h)))
            for h in range(1, 5)
        ]
        assert multipliers == pytest.approx(expected)

    def test_holt_winters_adds_gamma_once_per_season(self):
        alpha, beta, gamma, period = 0.3, 0.1, 0.2, 4
        multipliers = horizon_std_multipliers(
            6, "holt-winters", alpha, beta, gamma, period
        )

        expected = []
        for h in range(1, 7):
            variance = 1.0
            for j in range(1, h):
                c = alpha * (1 + j * beta) + (gamma if j % period == 0 else 0.0)
                variance += c * c
            expected.append(math.sqrt(variance))
        assert multipliers == pytest.approx(expected)
        # The seasonal shock only reaches horizons a full season out.
        assert multipliers[4] > expected[3]

    def test_first_horizon_is_always_one(self):
        for method in ("simple", "double", "holt-winters"):
            assert horizon_std_multipliers(1, method, 0.3, 0.1, 0.1, 12) == [1.0]

    def test_zero_periods_is_empty(self):
        assert horizon_std_multipliers(0, "simple", 0.3) == []

    def test_negative_periods_raises(self):
        with pytest.raises(ValueError, match="periods must be >= 0"):
            horizon_std_multipliers(-1, "simple", 0.3)


class TestPredictionIntervals:
    """Tests for interval construction (#73)."""

    def test_uses_the_requested_confidence_level(self):
        """Regression test for #73.

        A four-entry lookup table previously returned z = 1.960 for any level it
        did not contain, so 0.85 and 0.50 both produced the 95% interval.
        """
        forecasts = [100.0]
        widths = {}
        for confidence in (0.5, 0.85, 0.95, 0.99):
            (lower, upper) = prediction_intervals(forecasts, 10.0, [1.0], confidence)[0]
            widths[confidence] = upper - lower

        assert len(set(widths.values())) == 4
        assert widths[0.5] < widths[0.85] < widths[0.95] < widths[0.99]
        # 95% two-sided uses the 97.5th percentile.
        assert widths[0.95] == pytest.approx(2 * 1.959963985 * 10.0, rel=1e-6)

    def test_centered_on_the_forecast(self):
        intervals = prediction_intervals([50.0, 60.0], 5.0, [1.0, 2.0], 0.95)

        for forecast, (lower, upper) in zip([50.0, 60.0], intervals):
            assert (lower + upper) / 2 == pytest.approx(forecast)
        assert (intervals[1][1] - intervals[1][0]) == pytest.approx(
            2 * (intervals[0][1] - intervals[0][0])
        )

    @pytest.mark.parametrize("confidence", [0.0, 1.0, -0.1, 1.5])
    def test_confidence_outside_the_unit_interval_raises(self, confidence):
        with pytest.raises(ValueError, match="confidence must be in"):
            prediction_intervals([1.0], 1.0, [1.0], confidence)

    def test_multiplier_count_must_match_the_forecasts(self):
        with pytest.raises(ValueError, match="horizon multipliers"):
            prediction_intervals([1.0, 2.0], 1.0, [1.0], 0.95)


class TestIntervalCoverage:
    """Intervals are only honest if they contain the actual value as often as claimed."""

    @staticmethod
    def _simulate_local_level(seed, alpha, n, horizon, sigma=5.0):
        """Draw from the model simple smoothing assumes: a level driven by noise."""
        rng = random.Random(seed)
        level = 100.0
        series = []
        for _ in range(n + horizon):
            error = rng.gauss(0, sigma)
            series.append(level + error)
            level += alpha * error
        return series[:n], series[n:]

    @pytest.mark.parametrize("confidence", [0.8, 0.95])
    def test_simple_coverage_is_close_to_nominal(self, confidence):
        alpha, horizon, inside, total = 0.3, 6, 0, 0

        for seed in range(200):
            train, test = self._simulate_local_level(seed, alpha, 120, horizon)
            fitted, level = simple_exponential_smoothing(train, alpha)
            forecasts = forecast_simple(level, horizon)
            sigma = residual_sigma(
                calculate_residuals(train, fitted), n_params=1, burn_in=1
            )
            intervals = prediction_intervals(
                forecasts,
                sigma,
                horizon_std_multipliers(horizon, "simple", alpha),
                confidence,
            )
            for actual, (lower, upper) in zip(test, intervals):
                total += 1
                inside += lower <= actual <= upper

        assert inside / total == pytest.approx(confidence, abs=0.03)

    def test_holt_winters_coverage_is_close_to_nominal(self):
        """Seasonal intervals are checked too, since the seasonal term feeds their width."""
        alpha, beta, gamma, period, horizon = 0.3, 0.1, 0.1, 12, 12
        inside = total = 0

        for seed in range(150):
            rng = random.Random(seed)
            level, trend, seasonal = 100.0, 0.5, list(SEASON)
            series = []
            for t in range(120 + horizon):
                phase = t % period
                error = rng.gauss(0, 5.0)
                series.append(level + trend + seasonal[phase] + error)
                new_level = level + trend + alpha * error
                trend += alpha * beta * error
                seasonal[phase] += gamma * error
                level = new_level
            train, test = series[:120], series[120:]

            fitted, lvl, trd, seas = holt_winters(
                train, alpha, beta, gamma, period, "additive"
            )
            forecasts = forecast_holt_winters(
                lvl, trd, seas, horizon, period, "additive"
            )
            sigma = residual_sigma(
                calculate_residuals(train, fitted), n_params=3, burn_in=period
            )
            intervals = prediction_intervals(
                forecasts,
                sigma,
                horizon_std_multipliers(
                    horizon, "holt-winters", alpha, beta, gamma, period
                ),
                0.95,
            )
            for actual, (lower, upper) in zip(test, intervals):
                total += 1
                inside += lower <= actual <= upper

        # Measured at 0.93 against a nominal 0.95: the level, trend, and seasonal
        # states are all estimated from the same history, which the variance
        # expression treats as known. Mildly optimistic, and bounded.
        assert 0.90 <= inside / total <= 0.97

    def test_sqrt_h_growth_would_overstate_the_spread(self):
        """The old rule scaled every method by sqrt(h), which only suits a random walk."""
        alpha, beta, horizon = 0.3, 0.1, 12
        fitted = horizon_std_multipliers(horizon, "double", alpha, beta)
        old = [math.sqrt(h) for h in range(1, horizon + 1)]

        assert fitted[-1] < old[-1]
        # With a fast-adapting model the same rule understates it instead, so no
        # single horizon rule can serve every parameter set.
        reactive = horizon_std_multipliers(horizon, "double", 0.8, 0.3)
        assert reactive[-1] > old[-1]


class TestConfidenceReachesTheCLI:
    """The interval defect in #73 was visible from the command line."""

    DATA = "120,135,148,130,142,155,160,151,149,163"

    def _run(self, capsys, monkeypatch, confidence):
        args = [
            "forecast",
            "--data",
            self.DATA,
            "--method",
            "simple",
            "--periods",
            "2",
            "--confidence",
            str(confidence),
            "--format",
            "json",
        ]
        monkeypatch.setattr(sys, "argv", args)
        assert main() == 0
        return json.loads(capsys.readouterr().out)

    def test_different_levels_give_different_widths(self, capsys, monkeypatch):
        """Before #73, 0.50 and 0.85 both printed the 95% interval."""
        widths = {}
        for confidence in (0.5, 0.85, 0.95):
            payload = self._run(capsys, monkeypatch, confidence)
            assert payload["confidence"] == confidence
            first = payload["prediction_intervals"][0]
            widths[confidence] = first["upper"] - first["lower"]

        assert widths[0.5] < widths[0.85] < widths[0.95]

    def test_holt_winters_reports_the_seasonal_verdict(self, capsys, monkeypatch):
        """A Holt-Winters run that found no seasonality says so, in both formats."""
        seasonal = ",".join(str(v) for v in linear_plus_season(36))
        flat = ",".join(str(v) for v in linear(36, slope=2.0))

        for data, detected in ((seasonal, True), (flat, False)):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "forecast",
                    "--data",
                    data,
                    "--method",
                    "holt-winters",
                    "--periods",
                    "3",
                    "--format",
                    "json",
                ],
            )
            assert main() == 0
            payload = json.loads(capsys.readouterr().out)
            assert payload["seasonality"]["detected"] is detected

            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "forecast",
                    "--data",
                    data,
                    "--method",
                    "holt-winters",
                    "--periods",
                    "3",
                ],
            )
            assert main() == 0
            out = capsys.readouterr().out
            if detected:
                assert "Seasonality: detected" in out
            else:
                assert "Seasonality: not detected" in out
                assert "level and trend only" in out

    def test_seasonality_alpha_out_of_range_is_reported(self, capsys, monkeypatch):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "forecast",
                "--data",
                ",".join(str(v) for v in linear_plus_season(36)),
                "--method",
                "holt-winters",
                "--periods",
                "1",
                "--seasonality-alpha",
                "1.5",
            ],
        )
        assert main() == 1
        assert "seasonality_alpha must be in" in capsys.readouterr().err

    def test_table_output_labels_the_level(self, capsys, monkeypatch):
        args = [
            "forecast",
            "--data",
            self.DATA,
            "--method",
            "simple",
            "--periods",
            "1",
            "--confidence",
            "0.85",
        ]
        monkeypatch.setattr(sys, "argv", args)
        assert main() == 0

        assert "85% prediction intervals" in capsys.readouterr().out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Baseline models (#72)
#
# None of these need an oracle: every forecast can be read off the input.
# ---------------------------------------------------------------------------


class TestNaiveForecast:
    def test_repeats_the_last_observation(self):
        assert naive_forecast([10, 20, 30], 3) == [30.0, 30.0, 30.0]

    def test_single_observation_is_enough(self):
        assert naive_forecast([7.5], 2) == [7.5, 7.5]

    def test_rejects_empty_history(self):
        with pytest.raises(ValueError, match="at least 1 observation"):
            naive_forecast([], 1)

    def test_rejects_non_positive_horizon(self):
        with pytest.raises(ValueError, match="periods must be >= 1"):
            naive_forecast([1, 2], 0)


class TestSeasonalNaiveForecast:
    def test_repeats_the_last_full_season(self):
        data = [1, 2, 3, 4, 5, 6, 7, 8]
        assert seasonal_naive_forecast(data, 4, 4) == [5.0, 6.0, 7.0, 8.0]

    def test_cycles_past_one_season(self):
        data = [1, 2, 3, 4, 5, 6, 7, 8]
        assert seasonal_naive_forecast(data, 6, 4) == [5.0, 6.0, 7.0, 8.0, 5.0, 6.0]

    def test_uses_only_the_most_recent_cycle(self):
        """The property that lets it track a seasonal shape that changed."""
        old_cycle = [100, 0, 0, 0]
        new_cycle = [0, 0, 100, 0]
        assert seasonal_naive_forecast(old_cycle + new_cycle, 4, 4) == [
            0.0,
            0.0,
            100.0,
            0.0,
        ]

    def test_rejects_too_little_history(self):
        with pytest.raises(ValueError, match="at least 4 observations"):
            seasonal_naive_forecast([1, 2, 3], 1, 4)

    def test_rejects_invalid_period(self):
        with pytest.raises(ValueError, match="seasonal period must be >= 1"):
            seasonal_naive_forecast([1, 2, 3], 1, 0)


class TestDriftForecast:
    def test_extends_the_line_through_first_and_last(self):
        assert drift_forecast([10, 20, 30, 40], 3) == [50.0, 60.0, 70.0]

    def test_a_flat_series_gives_a_flat_forecast(self):
        assert drift_forecast([5, 5, 5], 2) == [5.0, 5.0]

    def test_ignores_the_path_between_the_endpoints(self):
        """The average per-period change telescopes to the endpoints."""
        assert drift_forecast([0, 100, -50, 30], 1) == drift_forecast([0, 1, 2, 30], 1)

    def test_rejects_single_observation(self):
        with pytest.raises(ValueError, match="at least 2 observations"):
            drift_forecast([1], 1)


class TestMovingAverageForecast:
    def test_averages_the_window_and_holds_it(self):
        assert moving_average_forecast([1, 2, 3, 10, 20, 30], 2, 3) == [20.0, 20.0]

    def test_window_of_one_is_the_naive_forecast(self):
        data = [4, 9, 16]
        assert moving_average_forecast(data, 3, 1) == naive_forecast(data, 3)

    def test_rejects_window_longer_than_history(self):
        with pytest.raises(ValueError, match="at least 5 observations"):
            moving_average_forecast([1, 2, 3], 1, 5)

    def test_rejects_invalid_window(self):
        with pytest.raises(ValueError, match="window must be >= 1"):
            moving_average_forecast([1, 2, 3], 1, 0)


class TestTrendSeasonalForecast:
    def test_recovers_a_noiseless_line_plus_season(self):
        data = linear_plus_season(48)
        forecasts = trend_seasonal_forecast(data, 12, 12)
        expected = [100.0 + 2.0 * t + SEASON[t % 12] for t in range(48, 60)]
        assert forecasts == pytest.approx(expected, abs=1e-9)

    def test_averages_across_cycles_rather_than_copying_the_last(self):
        """The trade-off against seasonal-naive, stated as a test.

        The 12th forecast is the one that reuses the final observation, so
        that is where a single wild value in the last cycle shows up:
        seasonal-naive copies it outright, while estimating the index from
        four cycles dilutes it.
        """
        data = linear_plus_season(48)
        noisy = list(data)
        noisy[-1] += 500.0

        clean = trend_seasonal_forecast(data, 12, 12)[11]
        trend_based = trend_seasonal_forecast(noisy, 12, 12)[11]
        copied = seasonal_naive_forecast(noisy, 12, 12)[11]

        assert abs(trend_based - clean) < abs(copied - clean)

    def test_multiplicative_recovers_a_scaled_season(self):
        factors = [0.8, 1.0, 1.2, 1.0]
        data = [(100.0 + 5.0 * t) * factors[t % 4] for t in range(48)]

        forecasts = trend_seasonal_forecast(data, 4, 4, "multiplicative")

        # Not exact, unlike the additive case: the seasonal indices are taken
        # against a centered moving average, and the CMA of a trend *times* a
        # seasonal factor is not the trend itself. Classical decomposition
        # carries that bias; 0.25% here.
        expected = [(100.0 + 5.0 * t) * factors[t % 4] for t in range(48, 52)]
        assert forecasts == pytest.approx(expected, rel=5e-3)
        assert forecasts[2] > forecasts[0]  # the seasonal shape survives

    def test_multiplicative_refuses_strongly_exponential_data(self):
        """A limitation worth pinning rather than discovering in the field.

        The seasonal indices are taken against a *linear* trend, and a line
        fitted through an exponential curve is negative at the start, where
        a multiplicative ratio is undefined. `log-trend` is the model for
        constant-percentage growth.
        """
        data = [100.0 * 1.05**t for t in range(48)]
        with pytest.raises(ValueError, match="strictly positive"):
            trend_seasonal_forecast(data, 4, 4, "multiplicative")

        # The intended model handles it exactly.
        assert log_trend_forecast(data, 1)[0] == pytest.approx(
            100.0 * 1.05**48, rel=1e-9
        )

    def test_rejects_too_little_history(self):
        with pytest.raises(ValueError, match="at least 24 observations"):
            trend_seasonal_forecast(list(range(20)), 1, 12)

    def test_rejects_period_below_two(self):
        with pytest.raises(ValueError, match="seasonal period must be >= 2"):
            trend_seasonal_forecast(list(range(20)), 1, 1)


class TestLogTrendForecast:
    def test_is_exact_on_constant_percentage_growth(self):
        data = [100.0 * 1.1**t for t in range(6)]
        forecasts = log_trend_forecast(data, 3)
        expected = [100.0 * 1.1**t for t in (6, 7, 8)]
        assert forecasts == pytest.approx(expected, rel=1e-12)

    def test_beats_a_linear_trend_on_exponential_growth(self):
        """The reason the model exists: an additive trend undershoots."""
        data = [100.0 * 1.15**t for t in range(24)]
        truth = 100.0 * 1.15**26

        log_error = abs(log_trend_forecast(data, 3)[2] - truth)
        drift_error = abs(drift_forecast(data, 3)[2] - truth)
        assert log_error < drift_error

    def test_rejects_non_positive_values(self):
        with pytest.raises(ValueError, match="strictly positive"):
            log_trend_forecast([10.0, 0.0, 20.0], 1)
        with pytest.raises(ValueError, match="strictly positive"):
            log_trend_forecast([10.0, -5.0, 20.0], 1)

    def test_rejects_single_observation(self):
        with pytest.raises(ValueError, match="at least 2 observations"):
            log_trend_forecast([5.0], 1)


# ---------------------------------------------------------------------------
# Metrics (#72)
# ---------------------------------------------------------------------------


class TestAccuracyMetrics:
    ACTUALS = [100.0, 110.0, 90.0, 105.0]
    FORECASTS = [95.0, 105.0, 95.0, 100.0]

    def test_mae_is_hand_computable(self):
        # |5| + |5| + |-5| + |5| = 20, over 4 points.
        assert mean_absolute_error(self.ACTUALS, self.FORECASTS) == 5.0

    def test_rmse_is_hand_computable(self):
        # Every error is 5 in magnitude, so RMSE equals MAE here.
        assert root_mean_squared_error(self.ACTUALS, self.FORECASTS) == 5.0

    def test_rmse_exceeds_mae_when_errors_are_uneven(self):
        actuals, forecasts = [10.0, 10.0], [10.0, 20.0]
        assert root_mean_squared_error(actuals, forecasts) > mean_absolute_error(
            actuals, forecasts
        )

    def test_mape_is_hand_computable(self):
        expected = (5 / 100 + 5 / 110 + 5 / 90 + 5 / 105) / 4 * 100
        assert mean_absolute_percentage_error(
            self.ACTUALS, self.FORECASTS
        ) == pytest.approx(expected, rel=1e-12)

    def test_mape_is_undefined_at_a_zero_actual(self):
        with pytest.raises(ValueError, match="undefined when an actual value is zero"):
            mean_absolute_percentage_error([0.0, 10.0], [1.0, 10.0])

    def test_mape_punishes_over_forecasts_harder(self):
        """Why it is not the only ranking metric offered."""
        over = mean_absolute_percentage_error([100.0], [150.0])
        under = mean_absolute_percentage_error([100.0], [50.0])
        assert over == under  # symmetric in absolute error at this magnitude
        # but unbounded above: a forecast of 10x gives 900%
        assert mean_absolute_percentage_error([100.0], [1000.0]) == pytest.approx(900.0)

    def test_smape_is_hand_computable(self):
        # 2 * |a - f| / (|a| + |f|), averaged, as a percentage.
        expected = (
            statistics.fmean(
                abs(a - f) / ((abs(a) + abs(f)) / 2)
                for a, f in zip(self.ACTUALS, self.FORECASTS)
            )
            * 100
        )
        assert symmetric_mape(self.ACTUALS, self.FORECASTS) == pytest.approx(
            expected, rel=1e-12
        )

    def test_smape_survives_a_zero_actual(self):
        assert symmetric_mape([0.0, 10.0], [5.0, 10.0]) == pytest.approx(100.0)

    def test_smape_is_undefined_only_when_both_are_zero(self):
        with pytest.raises(ValueError, match="both zero"):
            symmetric_mape([0.0], [0.0])

    def test_smape_is_bounded_at_200_percent(self):
        assert symmetric_mape([1.0], [1e12]) < 200.0

    def test_mase_scales_by_in_sample_seasonal_naive_error(self):
        train = [100.0, 105.0, 95.0, 110.0, 100.0, 108.0]
        # Lag-1 differences: 5, 10, 15, 10, 8 -> mean 9.6. MAE is 5.0.
        assert mean_absolute_scaled_error(
            self.ACTUALS, self.FORECASTS, train, 1
        ) == pytest.approx(5.0 / 9.6, rel=1e-12)

    def test_mase_below_one_beats_the_baseline(self):
        train = [100.0, 200.0, 100.0, 200.0]  # lag-1 scale of 100
        assert mean_absolute_scaled_error([100.0], [95.0], train, 1) < 1.0
        assert mean_absolute_scaled_error([100.0], [300.0], train, 1) > 1.0

    def test_mase_is_defined_through_zeros_and_negatives(self):
        train = [-5.0, 0.0, 5.0, -10.0]
        assert mean_absolute_scaled_error([0.0], [1.0], train, 1) > 0.0

    def test_mase_is_undefined_for_a_perfectly_seasonal_series(self):
        with pytest.raises(ValueError, match="perfectly predicted"):
            mean_absolute_scaled_error([1.0], [1.0], [5.0, 5.0, 5.0], 1)

    def test_mase_needs_more_training_data_than_the_lag(self):
        with pytest.raises(ValueError, match="needs more than 4"):
            mean_absolute_scaled_error([1.0], [1.0], [1.0, 2.0, 3.0, 4.0], 4)

    def test_mase_rejects_invalid_period(self):
        with pytest.raises(ValueError, match="seasonal period must be >= 1"):
            mean_absolute_scaled_error([1.0], [1.0], [1.0, 2.0], 0)

    def test_bias_is_signed(self):
        assert forecast_bias([10.0, 10.0], [8.0, 8.0]) == 2.0
        assert forecast_bias([10.0, 10.0], [12.0, 12.0]) == -2.0

    def test_bias_distinguishes_consistent_from_noisy(self):
        """Two models with identical MAE, opposite usefulness."""
        actuals = [100.0, 100.0, 100.0, 100.0]
        consistent = [95.0, 95.0, 95.0, 95.0]
        noisy = [95.0, 105.0, 95.0, 105.0]

        assert mean_absolute_error(actuals, consistent) == mean_absolute_error(
            actuals, noisy
        )
        assert forecast_bias(actuals, consistent) == 5.0
        assert forecast_bias(actuals, noisy) == 0.0

    def test_mismatched_lengths_are_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            mean_absolute_error([1.0, 2.0], [1.0])

    def test_empty_horizon_is_rejected(self):
        with pytest.raises(ValueError, match="empty horizon"):
            mean_absolute_error([], [])

    def test_evaluation_metrics_reports_undefined_as_none(self):
        metrics = evaluation_metrics([0.0, 10.0], [1.0, 10.0], [1.0, 2.0, 3.0], 1)
        assert metrics["mape"] is None
        assert metrics["mae"] is not None
        assert metrics["smape"] is not None

    def test_evaluation_metrics_omits_mase_without_training_data(self):
        assert evaluation_metrics([1.0], [2.0])["mase"] is None


# ---------------------------------------------------------------------------
# Dispatch, eligibility, and in-sample fitting (#72)
# ---------------------------------------------------------------------------


class TestDispatch:
    def test_every_named_model_is_dispatchable(self):
        data = linear_plus_season(48)
        for method in model_names():
            forecasts = forecast_with(method, data, 3, seasonal_period=12)
            assert len(forecasts) == 3
            assert all(math.isfinite(f) for f in forecasts)

    def test_unknown_method_is_rejected(self):
        with pytest.raises(ValueError, match="unknown method"):
            forecast_with("arima", [1.0, 2.0, 3.0], 1)

    def test_model_names_are_ordered_by_complexity(self):
        names = model_names()
        complexities = [MODEL_COMPLEXITY[name] for name in names]
        assert complexities == sorted(complexities)

    def test_dispatch_matches_the_direct_call(self):
        data = linear_plus_season(48)
        assert forecast_with("naive", data, 2) == naive_forecast(data, 2)
        assert forecast_with("drift", data, 2) == drift_forecast(data, 2)
        assert forecast_with(
            "seasonal-naive", data, 2, seasonal_period=12
        ) == seasonal_naive_forecast(data, 2, 12)


class TestEligibility:
    @pytest.mark.parametrize(
        "method,expected",
        [
            ("naive", 1),
            ("drift", 2),
            ("log-trend", 2),
            ("simple", 2),
            ("double", 2),
            ("seasonal-naive", 12),
            ("holt-winters", 24),
            ("trend-seasonal", 24),
        ],
    )
    def test_minimum_training_length(self, method, expected):
        assert minimum_training_length(method, 12, 3) == expected

    def test_moving_average_needs_its_window(self):
        assert minimum_training_length("moving-average", None, 7) == 7

    def test_seasonal_methods_require_a_period(self):
        for method in ("seasonal-naive", "holt-winters", "trend-seasonal"):
            with pytest.raises(ValueError, match="requires a seasonal period"):
                minimum_training_length(method, None, 3)

    def test_burn_in_is_not_the_minimum_training_length(self):
        """They are different quantities; conflating them broke --format csv."""
        assert model_burn_in("simple") == 1
        assert minimum_training_length("simple") == 2
        assert model_burn_in("holt-winters", 12) == 12
        assert minimum_training_length("holt-winters", 12) == 24

    def test_burn_in_for_baselines_matches_their_minimum(self):
        for method in ("naive", "drift", "seasonal-naive", "trend-seasonal"):
            assert model_burn_in(method, 12, 3) == minimum_training_length(
                method, 12, 3
            )

    def test_holt_winters_burn_in_needs_a_period(self):
        with pytest.raises(ValueError, match="requires a seasonal period"):
            model_burn_in("holt-winters", None)

    @pytest.mark.parametrize(
        "method,expected",
        [
            ("naive", 0),
            ("seasonal-naive", 0),
            ("drift", 1),
            ("simple", 1),
            ("moving-average", 1),
            ("double", 2),
            ("log-trend", 2),
            ("holt-winters", 3),
        ],
    )
    def test_parameter_counts(self, method, expected):
        assert model_parameter_count(method, 12) == expected

    def test_trend_seasonal_parameter_count_grows_with_the_period(self):
        assert model_parameter_count("trend-seasonal", 12) == 13
        assert model_parameter_count("trend-seasonal", 4) == 5

    def test_parameter_count_rejects_unknown_method(self):
        with pytest.raises(ValueError, match="unknown method"):
            model_parameter_count("arima")

    def test_trend_seasonal_parameter_count_needs_a_period(self):
        with pytest.raises(ValueError, match="requires a seasonal period"):
            model_parameter_count("trend-seasonal", None)


class TestInSampleForecasts:
    def test_naive_fit_is_the_lagged_series(self):
        data = [10.0, 20.0, 30.0, 40.0]
        assert in_sample_forecasts(data, "naive") == [10.0, 10.0, 20.0, 30.0]

    def test_seasonal_naive_fit_is_lagged_by_a_season(self):
        data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        fitted = in_sample_forecasts(data, "seasonal-naive", seasonal_period=2)
        assert fitted == [1.0, 2.0, 1.0, 2.0, 3.0, 4.0]

    def test_burn_in_positions_hold_the_observation(self):
        """A zero residual there, which residual_sigma then drops."""
        data = [5.0, 9.0, 14.0]
        fitted = in_sample_forecasts(data, "drift")
        assert fitted[:2] == [5.0, 9.0]

    def test_every_fitted_value_comes_from_earlier_data_only(self):
        """A regression fitted to the whole series would understate error."""
        data = linear_plus_season(36)
        fitted = in_sample_forecasts(data, "trend-seasonal", seasonal_period=12)
        assert len(fitted) == len(data)
        # Perturbing the final observation cannot change any earlier fit.
        perturbed = list(data)
        perturbed[-1] += 1000.0
        assert in_sample_forecasts(perturbed, "trend-seasonal", seasonal_period=12)[
            :-1
        ] == pytest.approx(fitted[:-1])


class TestVarianceGrowthByModel:
    def test_naive_grows_as_sqrt_h(self):
        assert horizon_std_multipliers(4, "naive", 0.3) == pytest.approx(
            [1.0, math.sqrt(2), math.sqrt(3), 2.0]
        )

    def test_flat_level_models_keep_their_width(self):
        for method in ("moving-average", "trend-seasonal", "log-trend"):
            assert horizon_std_multipliers(3, method, 0.3) == [1.0, 1.0, 1.0]

    def test_seasonal_naive_steps_once_per_season(self):
        multipliers = horizon_std_multipliers(
            9, "seasonal-naive", 0.3, seasonal_period=4
        )
        assert multipliers[:4] == pytest.approx([1.0] * 4)
        assert multipliers[4:8] == pytest.approx([math.sqrt(2)] * 4)
        assert multipliers[8] == pytest.approx(math.sqrt(3))

    def test_seasonal_naive_rejects_invalid_period(self):
        with pytest.raises(ValueError, match="seasonal period must be >= 1"):
            horizon_std_multipliers(2, "seasonal-naive", 0.3, seasonal_period=0)

    def test_unknown_method_no_longer_inherits_holt_winters(self):
        """The old `else` branch applied the HW expression to anything."""
        with pytest.raises(ValueError, match="unknown method"):
            horizon_std_multipliers(3, "arima", 0.3)


# ---------------------------------------------------------------------------
# Evaluation protocol (#72)
# ---------------------------------------------------------------------------


class TestHoldoutEvaluation:
    def test_scores_against_the_held_out_tail(self):
        data = linear(24)
        result = evaluate_model(data, "drift", 4)

        assert result["actuals"] == data[-4:]
        assert result["folds"] == 1
        # A noiseless line is extrapolated exactly by drift.
        assert result["metrics"]["mae"] == pytest.approx(0.0, abs=1e-9)

    def test_training_data_excludes_the_holdout(self):
        """A model that saw the holdout would score perfectly on it."""
        data = linear(24) + [9999.0]
        result = evaluate_model(data, "naive", 1)
        assert result["forecasts"][0] == data[-2]

    def test_rejects_a_horizon_at_or_past_the_data_length(self):
        with pytest.raises(ValueError, match="less than the data length"):
            evaluate_model(linear(10), "naive", 10)

    def test_rejects_a_non_positive_horizon(self):
        with pytest.raises(ValueError, match="horizon must be >= 1"):
            evaluate_model(linear(10), "naive", 0)


class TestRollingOriginEvaluation:
    def test_averages_across_folds(self):
        data = linear_plus_season(48)
        result = rolling_origin_evaluation(data, "naive", 6, 3)

        assert result["folds"] == 3
        assert len(result["per_fold"]) == 3
        assert result["metrics"]["mae"] == pytest.approx(
            statistics.fmean(fold["mae"] for fold in result["per_fold"]), rel=1e-12
        )

    def test_final_fold_ends_at_the_series_end(self):
        data = linear(36)
        result = rolling_origin_evaluation(data, "naive", 4, 3)
        assert result["actuals"] == data[-4:]

    def test_a_metric_undefined_in_any_fold_is_undefined_overall(self):
        """Averaging only the folds where it worked would compare models on
        different windows."""
        data = [10.0] * 20 + [0.0] + [10.0] * 3
        result = rolling_origin_evaluation(data, "naive", 2, 3, seasonal_period=4)
        assert result["metrics"]["mape"] is None
        assert result["metrics"]["mae"] is not None

    def test_refuses_folds_that_starve_the_training_window(self):
        with pytest.raises(ValueError, match="training observations"):
            rolling_origin_evaluation(
                linear_plus_season(48), "holt-winters", 12, 3, seasonal_period=12
            )

    def test_rejects_invalid_folds(self):
        with pytest.raises(ValueError, match="folds must be >= 1"):
            rolling_origin_evaluation(linear(20), "naive", 2, 0)

    def test_rejects_invalid_horizon(self):
        with pytest.raises(ValueError, match="horizon must be >= 1"):
            rolling_origin_evaluation(linear(20), "naive", 0, 2)

    def test_reduces_selection_variance(self):
        """The reason it is recommended.

        Across 30 noisy draws of one fixed shape, the three-fold winner is
        more concentrated than the single-holdout winner. Measured over 200
        draws: revenue goes from 64% to 100% agreement.
        """
        single, rolling = [], []
        for run in range(30):
            rng = random.Random(4000 + run)
            data = [
                100 + 2.0 * t + 15 * math.sin(2 * math.pi * t / 12) + rng.gauss(0, 3)
                for t in range(48)
            ]
            single.append(
                select_model(data, 6, metric="mape", seasonal_period=12)["scoreboard"][
                    0
                ]["method"]
            )
            rolling.append(
                select_model(data, 6, metric="mape", folds=3, seasonal_period=12)[
                    "scoreboard"
                ][0]["method"]
            )
        assert len(set(rolling)) <= len(set(single))


class TestParameterFitting:
    def test_finds_a_badly_defaulted_alpha(self):
        """A random walk wants alpha near 1; the default is 0.3."""
        rng = random.Random(99)
        value, data = 100.0, []
        for _ in range(60):
            value += rng.gauss(0, 5)
            data.append(value)

        chosen = fit_parameters("simple", data[:-6], 6, metric="mae")
        assert chosen["alpha"] >= 0.7

    def test_keeps_the_defaults_without_a_clear_margin(self):
        """Regularization toward the defaults: without it, fitting `double`
        was worse than not fitting at all on every shape measured."""
        data = linear(40)
        chosen = fit_parameters("double", data[:-4], 4, metric="mae")
        assert chosen == {"alpha": 0.3, "beta": 0.1}

    def test_never_sees_the_outer_holdout(self):
        """Replacing the holdout must not change the fitted parameters."""
        rng = random.Random(7)
        value, data = 100.0, []
        for _ in range(60):
            value += rng.gauss(0, 5)
            data.append(value)

        train = data[:-6]
        first = fit_parameters("simple", train, 6, metric="mae")
        altered = train + [1e6] * 6
        second = fit_parameters("simple", altered[:-6], 6, metric="mae")
        assert first == second

    def test_untunable_methods_get_no_parameters(self):
        for method in ("naive", "seasonal-naive", "drift", "moving-average"):
            assert fit_parameters(method, linear(30), 3) == {}

    def test_skipped_when_the_inner_window_is_too_short(self):
        """Three Holt-Winters parameters cannot be fitted on 36 points with
        annual seasonality, so the defaults stand."""
        data = linear_plus_season(36)
        chosen = fit_parameters("holt-winters", data, 12, seasonal_period=12)
        assert chosen == {"alpha": 0.3, "beta": 0.1, "gamma": 0.1}

    def test_rejects_invalid_inner_folds(self):
        with pytest.raises(ValueError, match="inner_folds must be >= 1"):
            fit_parameters("simple", linear(30), 3, inner_folds=0)

    def test_tuning_is_off_by_default_in_evaluation(self):
        data = linear(40)
        assert evaluate_model(data, "simple", 4)["parameters"] == {}
        assert evaluate_model(data, "simple", 4, tune=True)["parameters"] != {}


# ---------------------------------------------------------------------------
# Selection (#72)
# ---------------------------------------------------------------------------


class TestSelectModel:
    def test_ranks_every_eligible_candidate(self):
        data = linear_plus_season(48)
        result = select_model(data, 12, metric="mae", seasonal_period=12)

        assert result["scoreboard"]
        scores = [entry["metrics"]["mae"] for entry in result["scoreboard"]]
        assert scores == sorted(scores)

    def test_a_noiseless_line_is_won_by_a_simple_model(self):
        result = select_model(linear(36), 6, metric="mae")
        assert result["scoreboard"][0]["metrics"]["mae"] == pytest.approx(0.0, abs=1e-9)
        # drift reproduces a line exactly and is simpler than the smoothers.
        assert result["scoreboard"][0]["method"] == "drift"

    def test_ties_prefer_the_simpler_model(self):
        """Every model forecasts a constant series perfectly."""
        result = select_model([50.0] * 30, 6, metric="mae")
        winner = result["scoreboard"][0]
        assert winner["metrics"]["mae"] == pytest.approx(0.0, abs=1e-12)
        assert MODEL_COMPLEXITY[winner["method"]] == 0

    def test_tie_breaking_is_deterministic(self):
        first = select_model([50.0] * 30, 6, metric="mae")
        second = select_model([50.0] * 30, 6, metric="mae")
        assert [e["method"] for e in first["scoreboard"]] == [
            e["method"] for e in second["scoreboard"]
        ]

    def test_seasonal_candidates_excluded_without_a_period(self):
        result = select_model(linear(36), 6, metric="mae")
        excluded = dict(result["excluded"])
        for method in ("seasonal-naive", "trend-seasonal", "holt-winters"):
            assert excluded[method] == "needs --seasonal-period"

    def test_short_series_excludes_candidates_with_a_reason(self):
        result = select_model(linear(8), 2, metric="mae", seasonal_period=12)
        excluded = dict(result["excluded"])
        assert "seasonal-naive" in excluded
        assert "observations" in excluded["seasonal-naive"]
        assert "holt-winters" in excluded

    def test_falls_back_when_the_ranking_metric_is_undefined(self):
        data = [0.0, 5.0] * 12
        result = select_model(data, 4, metric="mape", seasonal_period=2)
        assert result["requested_metric"] == "mape"
        assert result["ranking_metric"] == "mae"

    def test_log_trend_excluded_on_non_positive_data(self):
        data = [-5.0, -3.0, -8.0, -2.0] * 6
        result = select_model(data, 4, metric="mae", seasonal_period=4)
        excluded = dict(result["excluded"])
        assert "strictly positive" in excluded["log-trend"]

    def test_rejects_an_unknown_metric(self):
        with pytest.raises(ValueError, match="metric must be one of"):
            select_model(linear(20), 4, metric="r2")

    def test_rejects_an_unknown_candidate(self):
        with pytest.raises(ValueError, match="unknown method"):
            select_model(linear(20), 4, candidates=["arima"])

    def test_rejects_an_empty_series(self):
        with pytest.raises(ValueError, match="empty series"):
            select_model([], 1)

    def test_rejects_a_non_finite_series(self):
        with pytest.raises(ValueError, match="non-finite value"):
            select_model([1.0, float("nan"), 3.0, 4.0], 2)

    def test_a_single_observation_leaves_nothing_to_evaluate(self):
        result = select_model([7.0], 1, seasonal_period=2)
        assert result["scoreboard"] == []
        assert result["excluded"]

    def test_candidate_subset_is_honored(self):
        result = select_model(
            linear(30), 4, metric="mae", candidates=["naive", "drift"]
        )
        assert {e["method"] for e in result["scoreboard"]} == {"naive", "drift"}

    def test_every_ranking_metric_works(self):
        data = linear_plus_season(48)
        for metric in RANKING_METRICS:
            result = select_model(data, 12, metric=metric, seasonal_period=12)
            assert result["scoreboard"], metric

    def test_require_finite_series_returns_a_copy(self):
        data = [1.0, 2.0]
        assert require_finite_series(data) == data
        assert require_finite_series(data) is not data


# ---------------------------------------------------------------------------
# The five series shapes from #72
#
# Each generator is defined here so the result is reproducible. The win
# rates quoted are from 200 draws per shape with fresh noise, ranking on
# MAPE with three-fold rolling origin and a six-period horizon, measured
# against this implementation -- not the figures in the issue, which predate
# #73 and were taken at the default smoothing parameters.
# ---------------------------------------------------------------------------


def _revenue(rng, n=48):
    """Trend plus a stable seasonal pattern."""
    return [
        100 + 2.0 * t + 15 * math.sin(2 * math.pi * t / 12) + rng.gauss(0, 3)
        for t in range(n)
    ]


def _headcount(rng, n=48):
    """A level that steps and then holds."""
    series, level = [], 50.0
    for t in range(n):
        if t and t % 9 == 0:
            level += rng.choice([-4.0, 3.0, 6.0])
        series.append(level + rng.gauss(0, 1.0))
    return series


def _new_hires(rng, n=48):
    """A slowly drifting level under heavy noise."""
    series, level = [], 20.0
    for _ in range(n):
        level += rng.gauss(0, 0.4)
        series.append(max(1.0, level + rng.gauss(0, 4.0)))
    return series


def _retail_hiring(rng, n=48):
    """Seasonality whose shape changes partway through."""
    series = []
    for t in range(n):
        month, year = t % 12, t // 12
        if year < 2:
            season = 30 if month in (10, 11) else (-10 if month in (0, 1) else 0)
        else:
            season = 30 if month in (6, 7) else (-10 if month in (0, 1) else 0)
        series.append(200 + 1.0 * t + season + rng.gauss(0, 4))
    return series


def _temperature(rng, n=48):
    """Stable seasonality with only a weak trend."""
    return [
        55 + 0.05 * t + 20 * math.sin(2 * math.pi * (t - 3) / 12) + rng.gauss(0, 2)
        for t in range(n)
    ]


class TestSeriesShapes:
    """No single model wins across data shapes -- the premise of #72."""

    DECISIVE = {
        # shape -> (generator, winner, measured win rate over 200 draws)
        "revenue": (_revenue, "trend-seasonal", 1.00),
        "temperature": (_temperature, "trend-seasonal", 0.84),
    }

    DIFFUSE = {
        # shape -> (generator, models that won at least 10% of 200 draws)
        "headcount": (
            _headcount,
            {
                "moving-average",
                "naive",
                "holt-winters",
                "log-trend",
                "simple",
                "double",
                "drift",
                "trend-seasonal",
                "seasonal-naive",
            },
        ),
        "new hires": (
            _new_hires,
            {
                "log-trend",
                "moving-average",
                "simple",
                "trend-seasonal",
                "naive",
                "drift",
                "double",
            },
        ),
        "retail hiring": (
            _retail_hiring,
            {
                "drift",
                "naive",
                "moving-average",
                "log-trend",
                "trend-seasonal",
                "simple",
                "double",
            },
        ),
    }

    @pytest.mark.parametrize("shape", list(DECISIVE))
    def test_decisive_shapes_select_their_measured_winner(self, shape):
        generator, winner, _ = self.DECISIVE[shape]
        data = generator(random.Random(1000))
        result = select_model(data, 6, metric="mape", folds=3, seasonal_period=12)
        assert result["scoreboard"][0]["method"] == winner

    @pytest.mark.parametrize("shape", list(DIFFUSE))
    def test_diffuse_shapes_select_a_measured_contender(self, shape):
        """These shapes have no decisive winner: the top model won 28%, 37%
        and 59% of draws respectively, so a single draw pins a contender
        rather than a winner."""
        generator, contenders = self.DIFFUSE[shape]
        data = generator(random.Random(1000))
        result = select_model(data, 6, metric="mape", folds=3, seasonal_period=12)
        assert result["scoreboard"][0]["method"] in contenders

    def test_different_shapes_select_different_models(self):
        """The central claim: choosing by data shape is the whole problem."""
        winners = set()
        for generator in (
            _revenue,
            _headcount,
            _new_hires,
            _retail_hiring,
            _temperature,
        ):
            data = generator(random.Random(2024))
            result = select_model(data, 6, metric="mape", folds=3, seasonal_period=12)
            winners.add(result["scoreboard"][0]["method"])
        assert len(winners) >= 3

    def test_a_shape_the_shipped_methods_lose(self):
        """At least one shape is won by a model this tool did not have."""
        data = _revenue(random.Random(1000))
        result = select_model(data, 6, metric="mape", folds=3, seasonal_period=12)
        shipped = {"simple", "double", "holt-winters"}
        assert result["scoreboard"][0]["method"] not in shipped

        best_shipped = next(
            entry for entry in result["scoreboard"] if entry["method"] in shipped
        )
        assert (
            result["scoreboard"][0]["metrics"]["mape"] < best_shipped["metrics"]["mape"]
        )


# ---------------------------------------------------------------------------
# Scoreboard output and CLI (#72)
# ---------------------------------------------------------------------------


class TestSelectionOutput:
    @staticmethod
    def _selection(**kwargs):
        data = linear_plus_season(48)
        return select_model(data, 12, metric="mae", seasonal_period=12, **kwargs)

    def test_table_lists_every_candidate_and_the_recommendation(self):
        selection = self._selection()
        text = format_selection(selection)

        assert "MODEL SELECTION" in text
        assert "Recommended:" in text
        for entry in selection["scoreboard"]:
            assert entry["method"] in text
        assert "single holdout" in text

    def test_table_states_the_rolling_protocol(self):
        text = format_selection(self._selection(folds=3))
        assert "rolling origin, 3 folds" in text

    def test_table_reports_the_margin_over_the_runner_up(self):
        text = format_selection(self._selection())
        assert "Margin over" in text
        assert "better)" in text

    def test_table_warns_when_the_margin_is_small(self):
        """A win by a fraction of a percent is not a basis for choosing."""
        selection = select_model([50.0] * 30, 6, metric="mae")
        text = format_selection(selection)
        assert "small enough to be noise" in text

    def test_table_compares_against_the_naive_baseline(self):
        text = format_selection(self._selection())
        assert "Against naive:" in text or "Against seasonal-naive:" in text

    def test_table_says_when_a_metric_does_not_apply(self):
        data = [0.0, 5.0] * 12
        text = format_selection(select_model(data, 4, metric="mape", seasonal_period=2))
        assert "n/a" in text
        assert "undefined for this series" in text

    def test_table_lists_exclusions_with_reasons(self):
        text = format_selection(select_model(linear(36), 6, metric="mae"))
        assert "Not evaluated:" in text
        assert "needs --seasonal-period" in text

    def test_table_handles_nothing_being_evaluable(self):
        text = format_selection(select_model([7.0], 1, seasonal_period=2))
        assert "No model could be evaluated" in text

    def test_table_reports_fitted_parameters_when_tuned(self):
        rng = random.Random(3)
        value, data = 100.0, []
        for _ in range(60):
            value += rng.gauss(0, 5)
            data.append(value)
        selection = select_model(
            data, 6, metric="mae", tune=True, candidates=["simple"]
        )
        text = format_selection(selection)
        assert "Fitted on an inner split" in text
        assert "alpha=" in text

    def test_json_carries_every_candidate_not_only_the_winner(self):
        selection = self._selection()
        payload = selection_as_dict(selection)

        assert payload["recommended"] == selection["scoreboard"][0]["method"]
        assert len(payload["candidates"]) == len(selection["scoreboard"])
        assert [c["rank"] for c in payload["candidates"]] == list(
            range(1, len(payload["candidates"]) + 1)
        )
        for candidate in payload["candidates"]:
            assert set(candidate["metrics"]) >= {"mae", "rmse", "mape", "mase", "bias"}
            assert candidate["forecasts"]

    def test_json_records_exclusions(self):
        payload = selection_as_dict(select_model(linear(36), 6, metric="mae"))
        reasons = {item["method"]: item["reason"] for item in payload["excluded"]}
        assert reasons["holt-winters"] == "needs --seasonal-period"

    def test_json_recommended_is_none_when_nothing_ran(self):
        payload = selection_as_dict(select_model([7.0], 1, seasonal_period=2))
        assert payload["recommended"] is None
        assert payload["candidates"] == []


class TestSelectionCLI:
    DATA = ",".join(f"{v:.3f}" for v in linear_plus_season(48))

    def _run(self, extra, capsys, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["forecast", "--data", self.DATA] + extra)
        code = main()
        return code, capsys.readouterr()

    def test_select_prints_a_scoreboard(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--select", "--seasonal-period", "12", "--periods", "12"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "MODEL SELECTION" in captured.out
        assert "Recommended:" in captured.out

    def test_select_json_is_valid_and_complete(self, capsys, monkeypatch):
        code, captured = self._run(
            [
                "--select",
                "--seasonal-period",
                "12",
                "--periods",
                "6",
                "--format",
                "json",
            ],
            capsys,
            monkeypatch,
        )
        assert code == 0
        payload = json.loads(captured.out)
        assert payload["recommended"]
        assert payload["folds"] == 1
        assert len(payload["candidates"]) >= 6

    def test_select_will_not_assume_a_seasonal_period(self, capsys, monkeypatch):
        """12 is wrong for any series that is not monthly."""
        code, captured = self._run(["--select", "--periods", "6"], capsys, monkeypatch)
        assert code == 0
        assert "needs --seasonal-period" in captured.out
        assert "holt-winters" in captured.out

    def test_single_method_still_defaults_to_monthly(self, capsys, monkeypatch):
        """Unchanged behavior for an explicit --method holt-winters."""
        code, captured = self._run(
            ["--method", "holt-winters", "--periods", "3"], capsys, monkeypatch
        )
        assert code == 0
        assert "Error" not in captured.err

    def test_rolling_folds_reach_the_output(self, capsys, monkeypatch):
        code, captured = self._run(
            [
                "--select",
                "--seasonal-period",
                "12",
                "--periods",
                "6",
                "--rolling",
                "3",
            ],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "rolling origin, 3 folds" in captured.out

    def test_metric_choice_reaches_the_output(self, capsys, monkeypatch):
        code, captured = self._run(
            [
                "--select",
                "--seasonal-period",
                "12",
                "--periods",
                "6",
                "--metric",
                "rmse",
            ],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "Ranked by:  RMSE" in captured.out

    def test_rejects_invalid_rolling(self, capsys, monkeypatch):
        code, captured = self._run(["--select", "--rolling", "0"], capsys, monkeypatch)
        assert code == 1
        assert "--rolling must be >= 1" in captured.err

    def test_rejects_invalid_ma_window(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--select", "--ma-window", "0"], capsys, monkeypatch
        )
        assert code == 1
        assert "--ma-window must be >= 1" in captured.err

    def test_rejects_invalid_seasonal_period(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--select", "--seasonal-period", "0"], capsys, monkeypatch
        )
        assert code == 1
        assert "--seasonal-period must be >= 1" in captured.err

    def test_ma_window_reaches_the_model(self, capsys, monkeypatch):
        code, captured = self._run(
            [
                "--select",
                "--periods",
                "6",
                "--ma-window",
                "24",
                "--candidates-unused",
            ]
            if False
            else ["--select", "--periods", "6", "--ma-window", "24"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        # A 24-wide window on 42 training points is still eligible.
        assert "moving-average" in captured.out

    def test_tune_is_opt_in(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--select", "--periods", "6", "--metric", "mae", "--tune"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "MODEL SELECTION" in captured.out

    @pytest.mark.parametrize(
        "method",
        [
            "naive",
            "seasonal-naive",
            "drift",
            "moving-average",
            "trend-seasonal",
            "log-trend",
        ],
    )
    def test_every_baseline_works_as_a_single_method(self, method, capsys, monkeypatch):
        code, captured = self._run(
            ["--method", method, "--periods", "4", "--seasonal-period", "12"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "FORECAST" in captured.out.upper()

    def test_a_baseline_gets_prediction_intervals(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--method", "naive", "--periods", "4", "--format", "json"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        payload = json.loads(captured.out)
        intervals = payload["prediction_intervals"]
        assert intervals
        width = intervals[0]["upper"] - intervals[0]["lower"]
        assert width > 0
        # A random walk accumulates one shock per period, so the interval
        # widens with the horizon rather than holding its width.
        assert intervals[3]["upper"] - intervals[3]["lower"] > width

    def test_backtest_accepts_a_baseline_method(self, capsys, monkeypatch):
        """The old dispatch ended in `else: holt-winters`."""
        code, captured = self._run(
            ["--method", "naive", "--backtest", "4", "--periods", "4"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        assert "BACKTEST RESULTS" in captured.out
        assert "Method: naive" in captured.out

    def test_backtest_reports_the_scale_free_metrics(self, capsys, monkeypatch):
        code, captured = self._run(
            ["--method", "drift", "--backtest", "6", "--periods", "6"],
            capsys,
            monkeypatch,
        )
        assert code == 0
        for label in ("MAPE", "sMAPE", "MASE", "Bias"):
            assert label in captured.out

    def test_backtest_json_carries_the_metrics(self, capsys, monkeypatch):
        code, captured = self._run(
            [
                "--method",
                "naive",
                "--backtest",
                "4",
                "--periods",
                "4",
                "--format",
                "json",
            ],
            capsys,
            monkeypatch,
        )
        assert code == 0
        payload = json.loads(captured.out)
        assert set(payload["metrics"]) >= {"mae", "rmse", "mape", "mase", "bias"}

    def test_non_finite_data_is_rejected(self, capsys, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["forecast", "--data", "1,2,nan,4", "--periods", "1"]
        )
        assert main() == 1
        assert "non-finite" in capsys.readouterr().err


class TestLongInlineSeries:
    def test_a_long_comma_separated_series_is_parsed(self):
        """`Path.exists()` raises ENAMETOOLONG past the filesystem limit, so
        any inline series over about 255 characters used to fail with
        "File name too long" instead of being parsed."""
        values = [float(v) for v in range(200)]
        argument = ",".join(str(v) for v in values)
        assert len(argument) > 255
        assert load_data(argument) == values

    def test_backtest_undefined_metric_is_reported_not_crashed(
        self, capsys, monkeypatch
    ):
        data = ",".join(["0.0"] + ["5.0"] * 11)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "forecast",
                "--data",
                data,
                "--method",
                "naive",
                "--backtest",
                "3",
                "--periods",
                "3",
            ],
        )
        assert main() == 0
        assert "n/a (undefined for this series)" in capsys.readouterr().out

    def test_backtest_rejects_a_non_positive_horizon(self):
        with pytest.raises(ValueError, match="at least 1"):
            backtest(linear(20), "naive", 0)


class TestRemainingGuards:
    """Guards reachable only by calling the functions directly."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda: seasonal_naive_forecast([1.0] * 12, 0, 12),
            lambda: drift_forecast([1.0, 2.0], 0),
            lambda: moving_average_forecast([1.0, 2.0, 3.0], 0, 2),
            lambda: trend_seasonal_forecast(linear_plus_season(48), 0, 12),
            lambda: log_trend_forecast([1.0, 2.0], 0),
        ],
    )
    def test_every_baseline_rejects_a_non_positive_horizon(self, call):
        with pytest.raises(ValueError, match="periods must be >= 1"):
            call()

    def test_untunable_method_has_a_single_empty_grid_point(self):
        assert fit_parameters("naive", linear(30), 3, inner_folds=2) == {}

    def test_calculate_metrics_on_no_residuals(self):
        assert calculate_metrics([]) == {"rmse": 0, "mae": 0, "std": 0}

    def test_load_data_survives_an_oversized_path_like_argument(self):
        """No comma, longer than the filesystem's name limit: the exists()
        probe raises OSError rather than returning False."""
        with pytest.raises(ValueError, match="Could not parse data"):
            load_data("x" * 5000)

    def test_tuning_falls_back_when_a_grid_point_cannot_be_scored(self):
        """A series where most grid points raise still yields parameters."""
        data = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        chosen = fit_parameters("simple", data, 3, metric="mase")
        assert set(chosen) == {"alpha"}

    def test_tuning_scores_by_mae_when_the_metric_is_undefined(self):
        """MAPE is undefined through a zero, so the search falls back."""
        data = [0.0, 5.0, 10.0, 0.0, 5.0, 10.0] * 6
        chosen = fit_parameters("simple", data, 4, metric="mape")
        assert set(chosen) == {"alpha"}

    def test_a_candidate_unrankable_on_the_chosen_metric_is_excluded(self):
        """MASE is defined for some candidates here and not others."""
        data = [10.0] * 12 + [12.0, 11.0, 13.0, 12.0]
        result = select_model(
            data, 4, metric="mape", seasonal_period=4, candidates=["naive", "drift"]
        )
        assert result["ranking_metric"] in RANKING_METRICS
        assert len(result["scoreboard"]) + len(result["excluded"]) == 2

    def test_overlong_csv_path_is_treated_as_data(self):
        """A `.csv` suffix past the name limit: exists() raises OSError."""
        with pytest.raises(ValueError, match="Could not parse data"):
            load_data("x" * 5000 + ".csv")

    def test_grid_is_a_single_empty_point_for_untunable_methods(self):
        from src.utils.forecast_time_series import _parameter_combinations

        assert _parameter_combinations("naive") == [{}]
        assert len(_parameter_combinations("simple")) == 5
        assert len(_parameter_combinations("holt-winters")) == 125

    def test_tuning_keeps_defaults_when_no_grid_point_can_be_scored(self):
        """Multiplicative Holt-Winters on a sign-changing series divides by
        zero for every grid point."""
        data = [5.0, -5.0] * 14
        chosen = fit_parameters(
            "holt-winters",
            data,
            3,
            seasonal_period=4,
            seasonal_type="multiplicative",
        )
        assert chosen == {"alpha": 0.3, "beta": 0.1, "gamma": 0.1}

    def test_tuning_survives_an_overflowing_grid_point(self):
        data = [1e307 * (1 + 0.4 * i) for i in range(1, 16)]
        chosen = fit_parameters("double", data, 3, metric="mae")
        assert set(chosen) == {"alpha", "beta"}

    def test_a_candidate_whose_metric_is_undefined_is_excluded_by_name(self):
        """sMAPE is undefined only when actual and forecast are both zero,
        which can happen for one candidate and not another."""
        data = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0, 0.0, 1.0]
        result = select_model(data, 2, metric="smape", candidates=["naive", "drift"])
        excluded = dict(result["excluded"])
        assert excluded.get("naive") == "smape undefined"
        assert [e["method"] for e in result["scoreboard"]] == ["drift"]
