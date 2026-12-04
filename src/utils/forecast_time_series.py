#!/usr/bin/env python3
"""
Time Series Forecasting with Prediction Intervals

Fits exponential smoothing models to time series data and generates point forecasts
with prediction intervals. Supports simple, double, and Holt-Winters exponential smoothing.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from src.utils.anova import f_sf
from src.utils.normal_gaussian import normal_ppf


def centered_moving_average(data, period):
    """
    Centered moving average of `data` over `period` observations.

    Returns a list the same length as `data`, with `None` where the window would
    run off either end. An even period uses the 2 x period weighting (half weight
    on the two end points) so the average stays centered on an observation
    rather than falling between two of them.

    A moving average one full season wide averages every phase of the cycle
    exactly once, so it removes seasonality and leaves trend. That is what makes
    it the right baseline to measure seasonal indices against: subtracting it
    cannot leave trend behind in the indices.
    """
    if period < 1:
        raise ValueError("seasonal period must be >= 1")

    n = len(data)
    half = period // 2
    result = [None] * n

    if period % 2 == 1:
        for t in range(half, n - half):
            result[t] = statistics.fmean(data[t - half : t + half + 1])
    else:
        for t in range(half, n - half):
            window = data[t - half : t + half + 1]
            interior = sum(window[1:-1])
            result[t] = (0.5 * window[0] + interior + 0.5 * window[-1]) / period

    return result


def trend_estimate(data, period):
    """
    Trend level at every observation, with no gaps.

    A centered moving average supplies the interior, where it tracks curvature
    the way a single fitted line cannot. It is undefined for the first and last
    half-season, so those are filled by extending a line fitted through the
    moving average itself.

    Dropping those ends instead would discard the most recent half-season from
    the seasonal estimate, which is the worst half to lose: when a seasonal
    shape is changing, that is the part describing its current form.
    """
    smoothed = centered_moving_average(data, period)
    defined = [t for t, level in enumerate(smoothed) if level is not None]

    slope, intercept = statistics.linear_regression(
        defined, [smoothed[t] for t in defined]
    )

    return [
        smoothed[t] if smoothed[t] is not None else intercept + slope * t
        for t in range(len(data))
    ]


def seasonal_indices(data, period, seasonal_type="additive"):
    """
    Estimate seasonal indices by classical decomposition.

    Each observation is compared against the centered moving average at the same
    point, so the trend is removed before the seasonal effect is measured. The
    per-phase averages are then normalized: additive indices sum to zero and
    multiplicative indices average to one, which is what makes them pure
    seasonal effects rather than a mixture of season and level.

    Returns a list of `period` indices, where element i applies to observations
    at positions i, i + period, i + 2 * period, ...
    """
    if period < 2:
        raise ValueError("seasonal period must be >= 2 to estimate seasonality")
    if len(data) < 2 * period:
        raise ValueError(
            f"estimating seasonality requires at least {2 * period} data points"
        )

    trend = trend_estimate(data, period)

    if seasonal_type == "multiplicative" and any(level <= 0 for level in trend):
        raise ValueError(
            "multiplicative seasonality requires strictly positive data; "
            "the detrended ratio is undefined where the trend is zero or negative"
        )

    by_phase = [[] for _ in range(period)]
    for t, (value, level) in enumerate(zip(data, trend)):
        if seasonal_type == "additive":
            by_phase[t % period].append(value - level)
        else:
            by_phase[t % period].append(value / level)

    raw = [statistics.fmean(phase) for phase in by_phase]

    # Normalize so the indices carry only seasonality: anything common to every
    # phase belongs to the level, not to the season.
    if seasonal_type == "additive":
        offset = statistics.fmean(raw)
        return [value - offset for value in raw]

    scale = statistics.fmean(raw)
    return [value / scale for value in raw]


def seasonality_p_value(data, period, seasonal_type="additive"):
    """
    Probability of seeing this much phase-to-phase variation with no seasonality.

    One-way ANOVA across the seasonal phases of the detrended series: if the
    position in the cycle carries no information, the phase means differ only by
    noise, and the ratio of between-phase to within-phase variance follows
    F(period - 1, n - period). A small p-value is evidence of real seasonality.

    The grouped values are residuals from a fitted trend rather than independent
    draws, so this is a screen for whether a seasonal term is worth carrying at
    all, not an exact test.
    """
    trend = trend_estimate(data, period)

    if seasonal_type == "additive":
        detrended = [value - level for value, level in zip(data, trend)]
    else:
        detrended = [value / level for value, level in zip(data, trend)]

    by_phase = [detrended[i::period] for i in range(period)]
    grand_mean = statistics.fmean(detrended)

    between = sum(
        len(phase) * (statistics.fmean(phase) - grand_mean) ** 2 for phase in by_phase
    )
    within = sum(
        (value - statistics.fmean(phase)) ** 2 for phase in by_phase for value in phase
    )

    df_between = period - 1
    df_within = len(detrended) - period

    if within == 0:
        # A perfectly repeating pattern: seasonal unless the series is constant.
        return 0.0 if between > 0 else 1.0

    f_stat = (between / df_between) / (within / df_within)
    return f_sf(f_stat, df_between, df_within)


def initial_components(data, period, seasonal_type="additive", seasonality_alpha=0.05):
    """
    Starting level, trend, and seasonal indices for Holt-Winters.

    The series is deseasonalized with the indices from `seasonal_indices`, and a
    least-squares line through the deseasonalized data supplies level and trend.
    Level is the fitted value one step *before* the first observation, which is
    where the smoothing recursion starts from.

    Seasonal indices are only estimated when `seasonality_p_value` clears
    `seasonality_alpha`. Without that gate, a series carrying no seasonality
    still gets indices fitted to its noise, and with only a handful of cycles to
    average they persist through the forecast: that cost 19% median accuracy on
    a series of level shifts. `seasonality_alpha=1` always estimates them and
    `0` never does.
    """
    if not 0 <= seasonality_alpha <= 1:
        raise ValueError(
            f"seasonality_alpha must be in [0, 1], got {seasonality_alpha}"
        )

    # The > 0 guard keeps seasonality_alpha=0 meaning "never", since a perfectly
    # repeating pattern has a p-value of exactly 0 and would otherwise pass.
    if (
        seasonality_alpha > 0
        and seasonality_p_value(data, period, seasonal_type) <= seasonality_alpha
    ):
        seasonal = seasonal_indices(data, period, seasonal_type)
    else:
        # Neutral indices leave the recursion as level plus trend, which is
        # Holt's method — the right model for a series with no seasonality.
        seasonal = [0.0] * period if seasonal_type == "additive" else [1.0] * period

    if seasonal_type == "additive":
        deseasonalized = [value - seasonal[t % period] for t, value in enumerate(data)]
    else:
        deseasonalized = [value / seasonal[t % period] for t, value in enumerate(data)]

    slope, intercept = statistics.linear_regression(range(len(data)), deseasonalized)

    # The recursion's first forecast is level + trend + seasonal[0], so level has
    # to sit at t = -1 for that to land on the fitted line at t = 0.
    return intercept - slope, slope, seasonal


def simple_exponential_smoothing(data, alpha=0.3):
    """
    Simple exponential smoothing (level only).

    Args:
        data: List of numeric values
        alpha: Smoothing parameter (0 < alpha <= 1)

    Returns:
        Tuple of (fitted_values, level)
    """
    if not data:
        raise ValueError("Data cannot be empty")

    fitted = []
    level = data[0]  # Initialize level with first observation

    for value in data:
        fitted.append(level)
        level = alpha * value + (1 - alpha) * level

    return fitted, level


def double_exponential_smoothing(data, alpha=0.3, beta=0.1):
    """
    Double exponential smoothing (Holt's method: level + trend).

    Args:
        data: List of numeric values
        alpha: Level smoothing parameter (0 < alpha <= 1)
        beta: Trend smoothing parameter (0 < beta <= 1)

    Returns:
        Tuple of (fitted_values, level, trend)
    """
    if len(data) < 2:
        raise ValueError("Double exponential smoothing requires at least 2 data points")

    fitted = []
    # A least-squares line through the whole series initializes level and trend.
    # Taking the trend from data[1] - data[0] instead would set it from two noisy
    # observations, and that error decays only over roughly 1 / (alpha * beta)
    # periods, inflating the residuals it is estimated from along the way.
    # Level sits one step before the first observation, since the recursion's
    # first forecast is level + trend.
    slope, intercept = statistics.linear_regression(range(len(data)), data)
    trend = slope
    level = intercept - slope

    for value in data:
        fitted.append(level + trend)
        new_level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level

    return fitted, level, trend


def holt_winters(
    data,
    alpha=0.3,
    beta=0.1,
    gamma=0.1,
    seasonal_period=12,
    seasonal_type="additive",
    seasonality_alpha=0.05,
):
    """
    Holt-Winters exponential smoothing (level + trend + seasonal).

    Args:
        data: List of numeric values
        alpha: Level smoothing parameter (0 < alpha <= 1)
        beta: Trend smoothing parameter (0 < beta <= 1)
        gamma: Seasonal smoothing parameter (0 < gamma <= 1)
        seasonal_period: Number of periods in a season
        seasonal_type: 'additive' or 'multiplicative'
        seasonality_alpha: Significance level the seasonal screen must clear
            before indices are estimated; see `initial_components`

    Returns:
        Tuple of (fitted_values, level, trend, seasonal_components)
    """
    if len(data) < 2 * seasonal_period:
        raise ValueError(
            f"Holt-Winters requires at least {2 * seasonal_period} data points"
        )

    level, trend, seasonal = initial_components(
        data, seasonal_period, seasonal_type, seasonality_alpha
    )

    fitted = []

    for idx, value in enumerate(data):
        season_idx = idx % seasonal_period

        # Forecast
        if seasonal_type == "additive":
            forecast = level + trend + seasonal[season_idx]
        else:  # multiplicative
            forecast = (level + trend) * seasonal[season_idx]

        fitted.append(forecast)

        # Update components
        if seasonal_type == "additive":
            new_level = alpha * (value - seasonal[season_idx]) + (1 - alpha) * (
                level + trend
            )
            trend = beta * (new_level - level) + (1 - beta) * trend
            seasonal[season_idx] = (
                gamma * (value - new_level) + (1 - gamma) * seasonal[season_idx]
            )
        else:  # multiplicative
            new_level = alpha * (
                value / seasonal[season_idx] if seasonal[season_idx] != 0 else value
            ) + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            seasonal[season_idx] = (
                gamma * (value / new_level if new_level != 0 else 1)
                + (1 - gamma) * seasonal[season_idx]
            )

        level = new_level

    return fitted, level, trend, seasonal


def forecast_simple(level, periods):
    """Generate forecasts using simple exponential smoothing."""
    return [level] * periods


def forecast_double(level, trend, periods):
    """Generate forecasts using double exponential smoothing."""
    return [level + (h + 1) * trend for h in range(periods)]


def forecast_holt_winters(
    level, trend, seasonal, periods, seasonal_period, seasonal_type="additive"
):
    """Generate forecasts using Holt-Winters."""
    forecasts = []
    for h in range(periods):
        season_idx = h % seasonal_period
        if seasonal_type == "additive":
            forecasts.append(level + (h + 1) * trend + seasonal[season_idx])
        else:  # multiplicative
            forecasts.append((level + (h + 1) * trend) * seasonal[season_idx])
    return forecasts


def calculate_residuals(data, fitted):
    """Calculate residuals between actual and fitted values."""
    return [actual - fit for actual, fit in zip(data, fitted)]


def calculate_metrics(residuals):
    """Calculate forecast accuracy metrics."""
    n = len(residuals)
    if n == 0:
        return {"rmse": 0, "mae": 0, "std": 0}

    mae = sum(abs(r) for r in residuals) / n
    mse = sum(r**2 for r in residuals) / n
    rmse = math.sqrt(mse)
    std = statistics.stdev(residuals) if n > 1 else 0

    return {"rmse": rmse, "mae": mae, "std": std}


def residual_sigma(residuals, n_params=0, burn_in=0):
    """
    One-step-ahead error standard deviation, corrected for fitted parameters.

    `burn_in` drops leading residuals produced while the smoothing recursion is
    still settling from its initial state; those reflect the initialization
    rather than the model's accuracy. `n_params` is the number of fitted
    quantities, removed from the denominator so the estimate is not biased low
    by the parameters that were chosen to make these residuals small.
    """
    usable = residuals[burn_in:]
    if not usable:
        raise ValueError("no residuals left after burn-in")

    dof = len(usable) - n_params
    if dof < 1:
        raise ValueError(
            f"not enough residuals ({len(usable)}) to estimate error "
            f"with {n_params} fitted parameters"
        )

    return math.sqrt(sum(r * r for r in usable) / dof)


def horizon_std_multipliers(
    periods, method, alpha, beta=0.0, gamma=0.0, seasonal_period=1
):
    """
    Per-horizon multipliers on the one-step error standard deviation.

    Forecast uncertainty grows with the horizon at a rate set by the model, not
    by a single universal rule. These are the standard additive-error
    exponential smoothing variance expressions: each future shock reaches the
    forecast through the level, and through the trend and seasonal terms where
    the model carries them.

        simple         var_h / sigma^2 = 1 + (h - 1) * alpha^2
        double         c_j = alpha * (1 + j * beta)
        holt-winters   c_j = alpha * (1 + j * beta) + gamma  (every seasonal_period steps)
                       var_h / sigma^2 = 1 + sum of c_j^2 for j = 1 .. h-1

    For a random walk these reduce to sqrt(h); for a model carrying a trend they
    grow faster, which is why one shared sqrt(h) rule understates the longer
    horizons of the trending and seasonal methods.

    Multiplicative seasonality has no closed form here, and reuses the
    additive-seasonal expression as an approximation.
    """
    if periods < 0:
        raise ValueError("periods must be >= 0")

    # Flat forecasts of a stationary level: the estimate does not drift with
    # the horizon, so the interval keeps its width.
    if method in ("moving-average", "trend-seasonal", "log-trend"):
        return [1.0] * periods

    # A random walk accumulates one shock per period.
    if method in ("naive", "drift"):
        return [math.sqrt(h) for h in range(1, periods + 1)]

    # Seasonal naive repeats one observation per season, so the variance
    # steps up once per complete season rather than every period.
    if method == "seasonal-naive":
        if seasonal_period < 1:
            raise ValueError("seasonal period must be >= 1")
        return [
            math.sqrt(1 + (h - 1) // seasonal_period) for h in range(1, periods + 1)
        ]

    if method not in ("simple", "double", "holt-winters"):
        raise ValueError(f"unknown method: {method}")

    multipliers = []
    for h in range(1, periods + 1):
        variance_ratio = 1.0
        for j in range(1, h):
            if method == "simple":
                c = alpha
            elif method == "double":
                c = alpha * (1 + j * beta)
            else:  # holt-winters
                c = alpha * (1 + j * beta)
                if seasonal_period > 0 and j % seasonal_period == 0:
                    c += gamma
            variance_ratio += c * c
        multipliers.append(math.sqrt(variance_ratio))

    return multipliers


def prediction_intervals(forecasts, sigma, multipliers, confidence=0.95):
    """
    Symmetric prediction intervals around each forecast.

    `sigma` is the one-step error standard deviation and `multipliers` scales it
    to each horizon — see `horizon_std_multipliers`. Both are required rather
    than defaulted, since a wrong horizon rule is invisible in the output.
    """
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if len(multipliers) != len(forecasts):
        raise ValueError(
            f"got {len(multipliers)} horizon multipliers for {len(forecasts)} forecasts"
        )

    # Two-sided interval: a 95% interval needs the 97.5th percentile.
    z = normal_ppf(1 - (1 - confidence) / 2)

    intervals = []
    for forecast, multiplier in zip(forecasts, multipliers):
        margin = z * sigma * multiplier
        intervals.append((forecast - margin, forecast + margin))

    return intervals


def load_data(data_arg):
    """Load data from CSV file or comma-separated values."""
    # A value containing a comma is a series, not a path, and is never
    # probed on disk: `Path.exists()` raises ENAMETOOLONG once the string
    # passes the filesystem's name limit, so any inline series longer than
    # about 255 characters -- roughly 32 monthly observations -- used to fail
    # with "File name too long" instead of being parsed.
    looks_like_path = "," not in data_arg
    try:
        is_csv_file = (
            looks_like_path
            and Path(data_arg).suffix == ".csv"
            and Path(data_arg).exists()
        )
    except OSError:
        is_csv_file = False

    if is_csv_file:
        path = Path(data_arg)
        # Load from CSV file (assume single column or first numeric column)
        with open(path, "r") as f:
            reader = csv.reader(f)
            data = []
            for row in reader:
                # Skip header if non-numeric
                try:
                    data.append(float(row[0]))
                except (ValueError, IndexError):
                    continue
            return require_finite_series(data)
    else:
        # Parse as comma-separated values
        try:
            values = [float(x.strip()) for x in data_arg.split(",")]
        except ValueError as e:
            raise ValueError(f"Could not parse data: {e}")
        return require_finite_series(values)


def format_output(
    data,
    fitted,
    forecasts,
    intervals,
    metrics,
    format_type="table",
    precision=2,
    confidence=0.95,
    seasonality=None,
):
    """Format output in table, JSON, or CSV format."""
    if format_type == "json":
        output = {
            "fitted": [round(f, precision) for f in fitted],
            "forecasts": [round(f, precision) for f in forecasts],
            "confidence": confidence,
            "prediction_intervals": [
                {"lower": round(x, precision), "upper": round(u, precision)}
                for x, u in intervals
            ],
            "metrics": {k: round(v, precision) for k, v in metrics.items()},
        }
        if seasonality is not None:
            output["seasonality"] = seasonality
        return json.dumps(output, indent=2)

    elif format_type == "csv":
        lines = ["period,type,value,lower,upper"]

        # Historical fitted values
        for i, (actual, fit) in enumerate(zip(data, fitted), start=1):
            lines.append(f"{i},fitted,{fit:.{precision}f},,")

        # Forecasts
        for i, (forecast, (lower, upper)) in enumerate(
            zip(forecasts, intervals), start=len(data) + 1
        ):
            lines.append(
                f"{i},forecast,{forecast:.{precision}f},{lower:.{precision}f},{upper:.{precision}f}"
            )

        return "\n".join(lines)

    else:  # table
        output = []
        output.append("\n" + "=" * 60)
        output.append("TIME SERIES FORECAST")
        output.append("=" * 60)

        # Metrics
        output.append("\nIn-Sample Metrics:")
        output.append(f"  RMSE: {metrics['rmse']:.{precision}f}")
        output.append(f"  MAE:  {metrics['mae']:.{precision}f}")
        output.append(f"  Residual Std: {metrics['std']:.{precision}f}")

        if seasonality is not None:
            if seasonality["detected"]:
                verdict = "detected"
            else:
                verdict = "not detected — forecasting level and trend only"
            output.append(
                f"\nSeasonality: {verdict} (p = {seasonality['p_value']:.4f})"
            )

        # Forecasts
        output.append(
            f"\nForecast ({len(forecasts)} periods), "
            f"{confidence:.0%} prediction intervals:"
        )
        output.append("-" * 60)
        output.append(f"{'Period':<8} {'Forecast':>12} {'Lower':>12} {'Upper':>12}")
        output.append("-" * 60)

        for i, (forecast, (lower, upper)) in enumerate(
            zip(forecasts, intervals), start=1
        ):
            output.append(
                f"{i:<8} {forecast:>12.{precision}f} {lower:>12.{precision}f} {upper:>12.{precision}f}"
            )

        output.append("=" * 60 + "\n")

        return "\n".join(output)


# ---------------------------------------------------------------------------
# Accuracy metrics
#
# All take (actuals, forecasts) over the same horizon. The scale-free ones
# have inputs they are undefined on, and each raises rather than returning a
# number that cannot be compared: a MAPE silently computed through a zero is
# worse than no MAPE.
# ---------------------------------------------------------------------------


def _check_pairs(actuals, forecasts):
    if len(actuals) != len(forecasts):
        raise ValueError(
            f"actuals and forecasts must be the same length, got "
            f"{len(actuals)} and {len(forecasts)}"
        )
    if not actuals:
        raise ValueError("cannot score an empty horizon")


def mean_absolute_error(actuals, forecasts):
    """Mean |actual - forecast|, in the units of the series."""
    _check_pairs(actuals, forecasts)
    return statistics.fmean(abs(a - f) for a, f in zip(actuals, forecasts))


def root_mean_squared_error(actuals, forecasts):
    """Square root of the mean squared error; penalizes large misses."""
    _check_pairs(actuals, forecasts)
    return math.sqrt(statistics.fmean((a - f) ** 2 for a, f in zip(actuals, forecasts)))


def mean_absolute_percentage_error(actuals, forecasts):
    """Mean |error| as a percentage of the actual.

    Undefined when any actual is zero. Also asymmetric: an over-forecast can
    exceed 100% while an under-forecast cannot, which is why it should not be
    the only ranking metric.
    """
    _check_pairs(actuals, forecasts)
    if any(a == 0 for a in actuals):
        raise ValueError("MAPE is undefined when an actual value is zero")
    return (
        statistics.fmean(abs((a - f) / a) for a, f in zip(actuals, forecasts)) * 100.0
    )


def symmetric_mape(actuals, forecasts):
    """Mean |error| over the average of |actual| and |forecast|, as a percentage.

    Defined through zeros as long as actual and forecast are not both zero,
    and bounded at 200%, so a single bad period cannot dominate the way it
    can with MAPE.
    """
    _check_pairs(actuals, forecasts)
    terms = []
    for a, f in zip(actuals, forecasts):
        denominator = (abs(a) + abs(f)) / 2.0
        if denominator == 0:
            raise ValueError(
                "sMAPE is undefined when an actual and its forecast are both zero"
            )
        terms.append(abs(a - f) / denominator)
    return statistics.fmean(terms) * 100.0


def mean_absolute_scaled_error(actuals, forecasts, train, seasonal_period=1):
    """MAE scaled by the in-sample seasonal naive MAE.

    Reads directly as "better or worse than the seasonal naive baseline":
    below 1 beats it, above 1 loses to it. Defined through zeros and negative
    values, which is why it is the default ranking metric here.

    The scale comes from the training data, not the horizon, so it does not
    change with the model being scored.
    """
    _check_pairs(actuals, forecasts)
    if seasonal_period < 1:
        raise ValueError("seasonal period must be >= 1")
    if len(train) <= seasonal_period:
        raise ValueError(
            f"MASE needs more than {seasonal_period} training observations to "
            f"scale by, got {len(train)}"
        )

    scale = statistics.fmean(
        abs(train[i] - train[i - seasonal_period])
        for i in range(seasonal_period, len(train))
    )
    if scale == 0:
        raise ValueError(
            "MASE is undefined when the training series is perfectly "
            "predicted by its own seasonal naive forecast"
        )
    return mean_absolute_error(actuals, forecasts) / scale


def forecast_bias(actuals, forecasts):
    """Mean signed error, actual minus forecast.

    Positive means the model forecasts low. Two models can tie on MAE while
    one is consistently off in one direction, which matters for anything the
    forecast is budgeted against.
    """
    _check_pairs(actuals, forecasts)
    return statistics.fmean(a - f for a, f in zip(actuals, forecasts))


def evaluation_metrics(actuals, forecasts, train=None, seasonal_period=1):
    """Every metric for one (actuals, forecasts) pair.

    A metric that is undefined for this input is `None` rather than absent,
    so the scoreboard can state that it does not apply instead of silently
    ranking on something else.
    """
    metrics = {
        "mae": mean_absolute_error(actuals, forecasts),
        "rmse": root_mean_squared_error(actuals, forecasts),
        "bias": forecast_bias(actuals, forecasts),
        "mape": None,
        "smape": None,
        "mase": None,
    }
    for key, fn in (
        ("mape", lambda: mean_absolute_percentage_error(actuals, forecasts)),
        ("smape", lambda: symmetric_mape(actuals, forecasts)),
    ):
        try:
            metrics[key] = fn()
        except ValueError:
            metrics[key] = None
    if train is not None:
        try:
            metrics["mase"] = mean_absolute_scaled_error(
                actuals, forecasts, train, seasonal_period
            )
        except ValueError:
            metrics["mase"] = None
    return metrics


# ---------------------------------------------------------------------------
# Baseline models
#
# Each is a pure function of (history, horizon) plus whatever structural
# argument it needs, and each returns `horizon` forecasts. They carry no
# fitted state, so they are exactly reproducible and testable without an
# oracle: `naive` and `seasonal-naive` in particular have forecasts that can
# be read straight off the input.
# ---------------------------------------------------------------------------


def require_finite_series(data):
    """Reject a series containing NaN or infinity.

    Without this a NaN propagates silently: every metric becomes NaN, and
    the scoreboard then *sorts* on NaN, whose comparisons are all false, so
    the ranking is whatever order the candidates happened to be built in.
    A missing observation has to be an error, not a ranking.
    """
    for index, value in enumerate(data):
        if not math.isfinite(value):
            raise ValueError(
                f"series contains a non-finite value ({value}) at position {index}"
            )
    return list(data)


def naive_forecast(data, periods):
    """Repeat the last observation.

    The optimal forecast for a random walk, and the reference point any
    trending model has to beat.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if not data:
        raise ValueError("naive forecast requires at least 1 observation")
    return [float(data[-1])] * periods


def seasonal_naive_forecast(data, periods, seasonal_period):
    """Repeat the observation from one full season back.

    Uses only the most recent cycle, so it tracks a seasonal shape that has
    changed rather than averaging the change away with older cycles.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if seasonal_period < 1:
        raise ValueError("seasonal period must be >= 1")
    if len(data) < seasonal_period:
        raise ValueError(
            f"seasonal naive forecast requires at least {seasonal_period} "
            f"observations, got {len(data)}"
        )
    last_season = data[-seasonal_period:]
    return [float(last_season[i % seasonal_period]) for i in range(periods)]


def drift_forecast(data, periods):
    """Last observation plus the average per-period change.

    The naive model's trending counterpart: the slope is the straight line
    through the first and last observation, which is what the mean of the
    successive differences reduces to.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if len(data) < 2:
        raise ValueError("drift forecast requires at least 2 observations")
    slope = (data[-1] - data[0]) / (len(data) - 1)
    return [float(data[-1] + slope * (h + 1)) for h in range(periods)]


def moving_average_forecast(data, periods, window):
    """Mean of the last `window` observations, held flat.

    Appropriate for a level that drifts slowly under heavy noise, where
    averaging beats reacting to the most recent point.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if window < 1:
        raise ValueError("moving average window must be >= 1")
    if len(data) < window:
        raise ValueError(
            f"moving average forecast requires at least {window} observations, "
            f"got {len(data)}"
        )
    level = statistics.fmean(data[-window:])
    return [float(level)] * periods


def trend_seasonal_forecast(data, periods, seasonal_period, seasonal_type="additive"):
    """Least-squares linear trend on deseasonalized data, seasonality reapplied.

    Estimates the seasonal shape from every available cycle, so it smooths
    noise that `seasonal-naive` inherits from the single most recent cycle --
    the trade-off being that it cannot track a seasonal shape that changes.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if seasonal_period < 2:
        raise ValueError("seasonal period must be >= 2")
    if len(data) < 2 * seasonal_period:
        raise ValueError(
            f"trend-seasonal forecast requires at least {2 * seasonal_period} "
            f"observations, got {len(data)}"
        )

    indices = seasonal_indices(data, seasonal_period, seasonal_type)

    if seasonal_type == "multiplicative":
        deseasonalized = [
            value / indices[i % seasonal_period] for i, value in enumerate(data)
        ]
    else:
        deseasonalized = [
            value - indices[i % seasonal_period] for i, value in enumerate(data)
        ]

    slope, intercept = statistics.linear_regression(
        range(len(deseasonalized)), deseasonalized
    )

    forecasts = []
    for h in range(periods):
        t = len(data) + h
        trend = intercept + slope * t
        index = indices[t % seasonal_period]
        forecasts.append(
            float(trend * index if seasonal_type == "multiplicative" else trend + index)
        )
    return forecasts


def log_trend_forecast(data, periods):
    """Linear trend fitted to the log of the series, exponentiated back.

    The right form for a series growing by a roughly constant percentage,
    where an additive trend understates later periods. Two caveats, both
    reported rather than applied silently: the data must be strictly
    positive, and exponentiating the mean of the log yields a *median*
    forecast, which sits below the mean of a right-skewed distribution.
    """
    if periods < 1:
        raise ValueError("periods must be >= 1")
    if len(data) < 2:
        raise ValueError("log-trend forecast requires at least 2 observations")
    if any(value <= 0 for value in data):
        raise ValueError("log-trend forecast requires strictly positive data")

    logs = [math.log(value) for value in data]
    slope, intercept = statistics.linear_regression(range(len(logs)), logs)
    return [
        float(math.exp(intercept + slope * (len(data) + h))) for h in range(periods)
    ]


# ---------------------------------------------------------------------------
# Model selection
#
# One dispatch point maps a method name to a forecast, and one table holds
# what each method needs in order to run. Everything else -- holdout,
# rolling origin, parameter fitting, the scoreboard -- is written against
# those two, so adding a model does not mean touching the evaluator.
# ---------------------------------------------------------------------------

# Lower is better for every rankable metric. `bias` is signed and cannot
# order models, so it is reported but not offered as a ranking metric.
RANKING_METRICS = ("mase", "mape", "mae", "rmse", "smape")

# Number of quantities each method estimates from the data. Used only to
# break ties, where the simpler model wins.
MODEL_COMPLEXITY = {
    "naive": 0,
    "seasonal-naive": 0,
    "drift": 1,
    "moving-average": 1,
    "simple": 1,
    "log-trend": 2,
    "double": 2,
    "holt-winters": 3,
    "trend-seasonal": 3,
}

# Smoothing parameters fitted per method, and the grid searched for each.
TUNABLE_PARAMETERS = {
    "simple": ("alpha",),
    "double": ("alpha", "beta"),
    "holt-winters": ("alpha", "beta", "gamma"),
}

PARAMETER_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)

# A grid point must beat the documented defaults by this fraction before it
# is adopted. Measured: without it, fitting `double` was worse than leaving
# it alone on every series shape tried.
TUNING_MARGIN = 0.05


def model_names():
    """Every selectable method, in increasing order of complexity."""
    return tuple(
        sorted(MODEL_COMPLEXITY, key=lambda name: (MODEL_COMPLEXITY[name], name))
    )


def minimum_training_length(method, seasonal_period=None, ma_window=3):
    """Observations a method needs before it can produce a forecast at all.

    Computed rather than assumed, so a candidate can be excluded with a
    stated reason instead of being run on insufficient data.
    """
    if method in ("seasonal-naive",):
        if seasonal_period is None:
            raise ValueError(f"{method} requires a seasonal period")
        return seasonal_period
    if method in ("trend-seasonal", "holt-winters"):
        if seasonal_period is None:
            raise ValueError(f"{method} requires a seasonal period")
        return 2 * seasonal_period
    if method == "moving-average":
        return ma_window
    if method == "naive":
        return 1
    return 2


def forecast_with(
    method,
    train,
    periods,
    seasonal_period=None,
    seasonal_type="additive",
    ma_window=3,
    alpha=0.3,
    beta=0.1,
    gamma=0.1,
    seasonality_alpha=0.05,
):
    """Forecast `periods` ahead from `train` using `method`.

    The single place a method name becomes a computation; the CLI, the
    backtest, and the selector all route through here so they cannot drift
    apart.
    """
    if method == "naive":
        return naive_forecast(train, periods)
    if method == "seasonal-naive":
        return seasonal_naive_forecast(train, periods, seasonal_period)
    if method == "drift":
        return drift_forecast(train, periods)
    if method == "moving-average":
        return moving_average_forecast(train, periods, ma_window)
    if method == "trend-seasonal":
        return trend_seasonal_forecast(train, periods, seasonal_period, seasonal_type)
    if method == "log-trend":
        return log_trend_forecast(train, periods)
    if method == "simple":
        _, level = simple_exponential_smoothing(train, alpha)
        return forecast_simple(level, periods)
    if method == "double":
        _, level, trend = double_exponential_smoothing(train, alpha, beta)
        return forecast_double(level, trend, periods)
    if method == "holt-winters":
        _, level, trend, seasonal = holt_winters(
            train,
            alpha,
            beta,
            gamma,
            seasonal_period,
            seasonal_type,
            seasonality_alpha,
        )
        return forecast_holt_winters(
            level, trend, seasonal, periods, seasonal_period, seasonal_type
        )
    raise ValueError(f"unknown method: {method}")


def model_burn_in(method, seasonal_period=None, ma_window=3):
    """Leading residuals that measure initialization rather than accuracy.

    Not the same quantity as `minimum_training_length`, which says how much
    history a method needs before it can forecast at all. The smoothing
    methods produce a fitted value from their first observation onward, and
    only the settling-in stretch is dropped: one point for simple, two for
    double, one full season for Holt-Winters.

    The baselines have no fitted value at all until they have enough history,
    so for them the two quantities do coincide.
    """
    if method == "simple":
        return 1
    if method == "double":
        return 2
    if method == "holt-winters":
        if seasonal_period is None:
            raise ValueError("holt-winters requires a seasonal period")
        return seasonal_period
    return minimum_training_length(method, seasonal_period, ma_window)


def model_parameter_count(method, seasonal_period=None):
    """Quantities a method estimates from the data, for the sigma correction."""
    if method == "naive" or method == "seasonal-naive":
        return 0
    if method in ("drift", "simple", "moving-average"):
        return 1
    if method in ("double", "log-trend"):
        return 2
    if method == "holt-winters":
        return 3
    if method == "trend-seasonal":
        if seasonal_period is None:
            raise ValueError("trend-seasonal requires a seasonal period")
        return 2 + (seasonal_period - 1)
    raise ValueError(f"unknown method: {method}")


def in_sample_forecasts(data, method, **context):
    """One-step-ahead forecasts made from expanding history.

    The baseline models carry no smoothing state, so they have no fitted
    series of their own. Rolling them one step at a time over the history is
    the honest in-sample analogue: every value is forecast from the data
    before it, never from itself. Fitting a regression to the whole series
    and calling its residuals forecast errors would understate the error
    instead, which is what the prediction intervals are built on.

    Positions before the method has enough history hold the observation
    itself, giving a zero residual; `model_burn_in` says how many, and
    `residual_sigma` drops exactly those.
    """
    burn_in = model_burn_in(
        method, context.get("seasonal_period"), context.get("ma_window", 3)
    )
    fitted = list(data[:burn_in])
    for end in range(burn_in, len(data)):
        fitted.append(forecast_with(method, data[:end], 1, **context)[0])
    return fitted


def _parameter_combinations(method):
    """Grid points for a method's tunable parameters, in deterministic order."""
    names = TUNABLE_PARAMETERS.get(method, ())
    if not names:
        return [{}]
    combinations = [{}]
    for name in names:
        combinations = [
            {**combination, name: value}
            for combination in combinations
            for value in PARAMETER_GRID
        ]
    return combinations


def fit_parameters(method, train, periods, metric="mase", inner_folds=3, **context):
    """Choose smoothing parameters on inner splits of the training data.

    The splits are nested: the search never sees the data the model is
    finally scored on. Fitting against the outer holdout instead reports the
    best a model could have done with hindsight, not what it will do next.

    Scored across several inner cutoffs rather than one. A single inner split
    of a short series is noisy enough that the search chases it: on 36
    training points, one-split tuning made Holt-Winters *worse* than its
    documented defaults on four of the five shapes measured in #72, because
    the grid point that best fit nine held-out points generalized badly.

    Tuning is skipped, and the defaults returned, whenever the inner
    training window would be too short for the method to be fitted
    meaningfully -- a search over data that barely satisfies the method's
    minimum is a search over noise.

    Returns the chosen parameters, or the defaults if nothing could be
    scored.
    """
    defaults = {"alpha": 0.3, "beta": 0.1, "gamma": 0.1}
    names = TUNABLE_PARAMETERS.get(method, ())
    if not names:
        return {}

    chosen = {name: defaults[name] for name in names}

    if inner_folds < 1:
        raise ValueError("inner_folds must be >= 1")

    required = minimum_training_length(
        method, context.get("seasonal_period"), context.get("ma_window", 3)
    )
    inner_horizon = min(periods, max(1, len(train) // 4))

    # The shortest inner training window the search would use. Require real
    # headroom over the method's minimum, not just satisfaction of it.
    shortest = len(train) - inner_horizon * inner_folds
    while inner_folds > 1 and shortest < required + inner_horizon:
        inner_folds -= 1
        shortest = len(train) - inner_horizon * inner_folds
    if shortest < required + inner_horizon:
        return chosen

    cutoffs = [
        len(train) - inner_horizon * (inner_folds - 1 - fold)
        for fold in range(inner_folds)
    ]

    def _score(candidate_params):
        """Mean inner-fold score for one grid point, or None if unscorable."""
        fold_scores = []
        for end in cutoffs:
            window = train[:end]
            inner_train = window[:-inner_horizon]
            inner_test = window[-inner_horizon:]
            try:
                forecasts = forecast_with(
                    method,
                    inner_train,
                    inner_horizon,
                    **{**context, **candidate_params},
                )
                scores = evaluation_metrics(
                    inner_test,
                    forecasts,
                    inner_train,
                    context.get("seasonal_period") or 1,
                )
            except (ValueError, ZeroDivisionError, OverflowError):
                fold_scores = []
                break
            # Falls back to MAE when the chosen metric is undefined for
            # this window; MAE is defined for any pair that scored at all.
            score = scores.get(metric)
            if score is None:
                score = scores["mae"]
            fold_scores.append(score)

        return statistics.fmean(fold_scores) if fold_scores else None

    # Score the documented defaults alongside the grid, and keep them unless
    # a grid point beats them by a clear margin. The inner score on a short
    # series carries enough noise that the best of 125 grid points is often
    # just the luckiest: regularizing toward the defaults is what stops
    # tuning from making `double` worse than not tuning at all, which it did
    # on every shape measured (MAE 6.4 -> 8.0 on a random walk).
    default_score = _score(chosen)

    best_params, best_score = None, None
    for candidate_params in _parameter_combinations(method):
        score = _score(candidate_params)
        if score is None:
            continue
        if best_score is None or score < best_score:
            best_params, best_score = candidate_params, score

    if best_params is None:
        return chosen
    if default_score is not None and best_score >= default_score * (
        1.0 - TUNING_MARGIN
    ):
        return chosen
    return best_params


def evaluate_model(data, method, horizon, metric="mase", tune=False, **context):
    """Single-holdout evaluation: train on all but the last `horizon` points.

    Cheap, and noisy enough that the winner is partly luck -- which is what
    `rolling_origin_evaluation` exists to reduce.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if horizon >= len(data):
        raise ValueError("horizon must be less than the data length")

    train, test = data[:-horizon], data[-horizon:]
    parameters = (
        fit_parameters(method, train, horizon, metric, **context) if tune else {}
    )
    forecasts = forecast_with(method, train, horizon, **{**context, **parameters})
    metrics = evaluation_metrics(
        test, forecasts, train, context.get("seasonal_period") or 1
    )
    return {
        "metrics": metrics,
        "parameters": parameters,
        "forecasts": forecasts,
        "actuals": list(test),
        "folds": 1,
    }


def rolling_origin_evaluation(
    data, method, horizon, folds, metric="mase", tune=False, **context
):
    """Repeat the holdout evaluation at successive cutoffs and average.

    The only honest way to compare models on a short series: a single split
    scores each model on one arbitrary window, and on 12 held-out points the
    gap between two models is routinely smaller than the gap between two
    windows of the same model.

    Metrics are averaged across folds. A metric undefined in any fold is
    `None` overall rather than an average over the folds where it happened to
    work, since that would compare models on different windows.
    """
    if folds < 1:
        raise ValueError("folds must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    required = minimum_training_length(
        method, context.get("seasonal_period"), context.get("ma_window", 3)
    )
    smallest_train = len(data) - horizon * folds
    if smallest_train < required:
        raise ValueError(
            f"{folds} folds of {horizon} periods leaves {smallest_train} "
            f"training observations; {method} needs {required}"
        )

    per_fold = []
    for fold in range(folds):
        end = len(data) - horizon * (folds - 1 - fold)
        window = data[:end]
        per_fold.append(
            evaluate_model(window, method, horizon, metric, tune, **context)
        )

    averaged = {}
    for key in per_fold[0]["metrics"]:
        values = [fold["metrics"][key] for fold in per_fold]
        averaged[key] = (
            None if any(value is None for value in values) else statistics.fmean(values)
        )

    return {
        "metrics": averaged,
        "parameters": per_fold[-1]["parameters"],
        "forecasts": per_fold[-1]["forecasts"],
        "actuals": per_fold[-1]["actuals"],
        "folds": folds,
        "per_fold": [fold["metrics"] for fold in per_fold],
    }


def select_model(
    data, horizon, metric="mase", folds=1, tune=False, candidates=None, **context
):
    """Score every eligible candidate and rank them.

    Returns the scoreboard (rankable candidates, best first), the candidates
    excluded and why, and the metric actually ranked on -- which may not be
    the one requested, if it is undefined for this series.

    Ranking is `(metric, complexity, name)`: on a tie the simpler model wins,
    which is both the defensible choice and stable across runs.
    """
    if metric not in RANKING_METRICS:
        raise ValueError(
            f"metric must be one of {', '.join(RANKING_METRICS)}, got {metric!r}"
        )
    if not data:
        raise ValueError("cannot select a model for an empty series")
    require_finite_series(data)

    names = list(candidates) if candidates is not None else list(model_names())
    seasonal_period = context.get("seasonal_period")

    scoreboard, excluded = [], []
    for name in names:
        if name not in MODEL_COMPLEXITY:
            raise ValueError(f"unknown method: {name}")
        if seasonal_period is None and name in (
            "seasonal-naive",
            "trend-seasonal",
            "holt-winters",
        ):
            excluded.append((name, "needs --seasonal-period"))
            continue
        try:
            if folds > 1:
                result = rolling_origin_evaluation(
                    data, name, horizon, folds, metric, tune, **context
                )
            else:
                result = evaluate_model(data, name, horizon, metric, tune, **context)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            excluded.append((name, str(exc)))
            continue
        scoreboard.append({"method": name, **result})

    ranking_metric = metric
    if scoreboard and all(entry["metrics"][metric] is None for entry in scoreboard):
        ranking_metric = "mae"

    rankable = [
        entry for entry in scoreboard if entry["metrics"][ranking_metric] is not None
    ]
    for entry in scoreboard:
        if entry["metrics"][ranking_metric] is None:
            excluded.append((entry["method"], f"{ranking_metric} undefined"))

    rankable.sort(
        key=lambda entry: (
            entry["metrics"][ranking_metric],
            MODEL_COMPLEXITY[entry["method"]],
            entry["method"],
        )
    )

    return {
        "scoreboard": rankable,
        "excluded": excluded,
        "ranking_metric": ranking_metric,
        "requested_metric": metric,
        "horizon": horizon,
        "folds": folds,
    }


def _format_metric(value, precision, suffix=""):
    return "n/a" if value is None else f"{value:.{precision}f}{suffix}"


def format_selection(selection, precision=2):
    """Render the scoreboard, the recommendation, and what it was measured on.

    The margin over the runner-up and over the naive baseline is stated
    alongside the winner, because a win by a fraction of a percent on a dozen
    held-out points is not a basis for choosing a model and the output should
    not imply that it is.
    """
    metric = selection["ranking_metric"]
    lines = ["", "=" * 72, "MODEL SELECTION", "=" * 72]

    protocol = (
        f"rolling origin, {selection['folds']} folds"
        if selection["folds"] > 1
        else "single holdout"
    )
    lines.append(
        f"\nEvaluation: {protocol}, {selection['horizon']} periods held out per fold"
    )
    lines.append(f"Ranked by:  {metric.upper()} (lower is better)")
    if metric != selection["requested_metric"]:
        lines.append(
            f"            {selection['requested_metric'].upper()} was requested but is "
            f"undefined for this series"
        )

    header = (
        f"\n{'Model':<16} {'MASE':>8} {'MAPE':>9} {'sMAPE':>9} "
        f"{'MAE':>10} {'RMSE':>10} {'Bias':>10}"
    )
    lines.append(header)
    lines.append("-" * 72)

    for entry in selection["scoreboard"]:
        m = entry["metrics"]
        lines.append(
            f"{entry['method']:<16} "
            f"{_format_metric(m['mase'], 3):>8} "
            f"{_format_metric(m['mape'], 2, '%'):>9} "
            f"{_format_metric(m['smape'], 2, '%'):>9} "
            f"{_format_metric(m['mae'], precision):>10} "
            f"{_format_metric(m['rmse'], precision):>10} "
            f"{_format_metric(m['bias'], precision):>10}"
        )

    if selection["excluded"]:
        lines.append("\nNot evaluated:")
        for name, reason in selection["excluded"]:
            lines.append(f"  {name:<16} {reason}")

    if not selection["scoreboard"]:
        lines.append("\nNo model could be evaluated on this series.")
        lines.append("=" * 72)
        return "\n".join(lines)

    best = selection["scoreboard"][0]
    best_score = best["metrics"][metric]
    lines.append(f"\nRecommended: {best['method']}")
    if best["parameters"]:
        fitted = ", ".join(
            f"{name}={value}" for name, value in sorted(best["parameters"].items())
        )
        lines.append(f"  Fitted on an inner split: {fitted}")

    if len(selection["scoreboard"]) > 1:
        runner_up = selection["scoreboard"][1]
        margin = runner_up["metrics"][metric] - best_score
        relative = (
            (margin / runner_up["metrics"][metric] * 100)
            if runner_up["metrics"][metric]
            else 0.0
        )
        lines.append(
            f"  Margin over {runner_up['method']}: "
            f"{margin:.3f} {metric.upper()} ({relative:.1f}% better)"
        )
        if relative < 5.0:
            lines.append(
                "  That margin is small enough to be noise on this much held-out "
                "data; prefer the simpler model unless it is a tie you care about."
            )

    baselines = {
        entry["method"]: entry["metrics"][metric]
        for entry in selection["scoreboard"]
        if entry["method"] in ("naive", "seasonal-naive")
    }
    for name, score in sorted(baselines.items()):
        if best["method"] == name:
            continue
        if score and score > 0:
            lines.append(
                f"  Against {name}: {(score - best_score) / score * 100:.1f}% better"
            )

    lines.append("=" * 72)
    return "\n".join(lines)


def selection_as_dict(selection, precision=2):
    """The full scoreboard as JSON-ready data, every candidate included."""

    def _round(value):
        return None if value is None else round(value, precision + 4)

    return {
        "ranking_metric": selection["ranking_metric"],
        "requested_metric": selection["requested_metric"],
        "horizon": selection["horizon"],
        "folds": selection["folds"],
        "recommended": (
            selection["scoreboard"][0]["method"] if selection["scoreboard"] else None
        ),
        "candidates": [
            {
                "method": entry["method"],
                "rank": rank,
                "parameters": entry["parameters"],
                "metrics": {
                    key: _round(value) for key, value in entry["metrics"].items()
                },
                "forecasts": [round(f, precision) for f in entry["forecasts"]],
            }
            for rank, entry in enumerate(selection["scoreboard"], start=1)
        ],
        "excluded": [
            {"method": name, "reason": reason} for name, reason in selection["excluded"]
        ],
    }


def backtest(data, method, periods, **kwargs):
    """
    Backtest by holding out last `periods` observations and comparing
    forecasts to actual values.

    Routed through `forecast_with`, so every method -- baselines included --
    is backtested by the same code path the CLI and the selector use. The
    previous dispatch here ended in an `else` that meant Holt-Winters, which
    would have silently backtested the wrong model for any new method.

    Reports every metric, not just RMSE and MAE, so one run is enough to
    compare a method against a baseline on a scale-free measure.
    """
    if periods >= len(data):
        raise ValueError("Backtest periods must be less than data length")
    if periods < 1:
        raise ValueError("Backtest periods must be at least 1")

    train = data[:-periods]
    test = data[-periods:]

    context = {
        "seasonal_period": kwargs.get("seasonal_period", 12),
        "seasonal_type": kwargs.get("seasonal_type", "additive"),
        "ma_window": kwargs.get("ma_window", 3),
        "alpha": kwargs.get("alpha", 0.3),
        "beta": kwargs.get("beta", 0.1),
        "gamma": kwargs.get("gamma", 0.1),
        "seasonality_alpha": kwargs.get("seasonality_alpha", 0.05),
    }
    forecasts = forecast_with(method, train, periods, **context)

    metrics = evaluation_metrics(
        test, forecasts, train, context["seasonal_period"] or 1
    )
    return {
        "forecasts": forecasts,
        "actuals": list(test),
        "rmse": metrics["rmse"],
        "mae": metrics["mae"],
        "metrics": metrics,
    }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Time Series Forecasting with Prediction Intervals",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple exponential smoothing, 6-period forecast
  forecast --data 120,135,148,130,142,155,160 --method simple --periods 6

  # Double exponential smoothing from CSV file
  forecast --data sales.csv --method double --periods 12

  # Holt-Winters with weekly seasonality
  forecast --data data.csv --method holt-winters --seasonal-period 7 --periods 14

  # Backtest: evaluate accuracy on last 4 observations
  forecast --data data.csv --method double --periods 4 --backtest 4
        """,
    )

    parser.add_argument(
        "--data", required=True, help="CSV file path or comma-separated values"
    )
    parser.add_argument(
        "--method",
        choices=list(model_names()),
        default="simple",
        help="Forecasting method (default: simple)",
    )
    parser.add_argument(
        "--periods",
        type=int,
        default=1,
        help="Number of periods to forecast (default: 1)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.3,
        help="Level smoothing parameter (default: 0.3)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.1,
        help="Trend smoothing parameter (default: 0.1)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="Seasonal smoothing parameter (default: 0.1)",
    )
    parser.add_argument(
        "--seasonal-period",
        type=int,
        default=None,
        help=(
            "Seasonal period, e.g. 12 for monthly or 7 for daily. Defaults to "
            "12 for a single seasonal --method, but --select will not assume a "
            "period: seasonal candidates are excluded unless you pass one, "
            "since 12 is wrong for any series that is not monthly"
        ),
    )
    parser.add_argument(
        "--seasonal-type",
        choices=["additive", "multiplicative"],
        default="additive",
        help="Seasonal component type (default: additive)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="Confidence level for prediction intervals (default: 0.95)",
    )
    parser.add_argument(
        "--format",
        choices=["table", "json", "csv"],
        default="table",
        dest="output_format",
        help="Output format (default: table)",
    )
    parser.add_argument(
        "--precision", type=int, default=2, help="Decimal precision (default: 2)"
    )
    parser.add_argument(
        "--backtest",
        type=int,
        metavar="K",
        help="Hold out last K observations for backtesting",
    )
    parser.add_argument(
        "--select",
        action="store_true",
        help=(
            "Evaluate every eligible model on held-out history and print a "
            "ranked scoreboard with a recommendation"
        ),
    )
    parser.add_argument(
        "--rolling",
        type=int,
        default=1,
        metavar="FOLDS",
        help=(
            "Evaluate at FOLDS successive cutoffs and average each metric "
            "(default: 1, a single holdout). More folds give a more reliable "
            "ranking on a short series"
        ),
    )
    parser.add_argument(
        "--metric",
        choices=list(RANKING_METRICS),
        default="mase",
        help=(
            "Metric to rank by; lower is better for all of them (default: "
            "mase, which is defined through zeros and reads as better or "
            "worse than seasonal naive)"
        ),
    )
    parser.add_argument(
        "--ma-window",
        type=int,
        default=3,
        help="Window for the moving-average model (default: 3)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help=(
            "Fit alpha/beta/gamma by grid search on inner splits of the "
            "training data instead of using --alpha/--beta/--gamma as given. "
            "Off by default: on 48-observation series it improved `simple` by "
            "about 14% where the default alpha was badly wrong, but made "
            "`double` worse (median MAE 6.4 to 8.2 on a random walk), and "
            "there is not enough data to fit three Holt-Winters parameters"
        ),
    )
    parser.add_argument(
        "--seasonality-alpha",
        type=float,
        default=0.05,
        help=(
            "Significance level the seasonal screen must clear before "
            "Holt-Winters estimates seasonal indices; 1 always estimates them, "
            "0 never does (default: 0.05)"
        ),
    )

    args = parser.parse_args()

    try:
        # Load data
        data = load_data(args.data)

        if not data:
            print("Error: No data loaded", file=sys.stderr)
            return 1

        # Validate parameters
        if not 0 < args.alpha <= 1:
            print("Error: alpha must be in (0, 1]", file=sys.stderr)
            return 1
        if not 0 < args.beta <= 1:
            print("Error: beta must be in (0, 1]", file=sys.stderr)
            return 1
        if not 0 < args.gamma <= 1:
            print("Error: gamma must be in (0, 1]", file=sys.stderr)
            return 1
        if not 0 < args.confidence < 1:
            print("Error: confidence must be in (0, 1)", file=sys.stderr)
            return 1
        if args.rolling < 1:
            print("Error: --rolling must be >= 1", file=sys.stderr)
            return 1
        if args.ma_window < 1:
            print("Error: --ma-window must be >= 1", file=sys.stderr)
            return 1

        # A seasonal --method keeps the documented monthly default. --select
        # does not: assuming 12 would quietly fit monthly seasonality to a
        # weekly or quarterly series across every seasonal candidate.
        seasonal_period = args.seasonal_period
        if seasonal_period is None and not args.select:
            seasonal_period = 12
        if seasonal_period is not None and seasonal_period < 1:
            print("Error: --seasonal-period must be >= 1", file=sys.stderr)
            return 1

        # Selection mode
        if args.select:
            horizon = args.backtest or args.periods
            selection = select_model(
                data,
                horizon,
                metric=args.metric,
                folds=args.rolling,
                tune=args.tune,
                seasonal_period=seasonal_period,
                seasonal_type=args.seasonal_type,
                ma_window=args.ma_window,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                seasonality_alpha=args.seasonality_alpha,
            )
            if args.output_format == "json":
                print(
                    json.dumps(selection_as_dict(selection, args.precision), indent=2)
                )
            else:
                print(format_selection(selection, args.precision))
            return 0

        # Backtest mode
        if args.backtest:
            result = backtest(
                data,
                args.method,
                args.backtest,
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                seasonal_period=seasonal_period,
                seasonal_type=args.seasonal_type,
                seasonality_alpha=args.seasonality_alpha,
                ma_window=args.ma_window,
            )

            if args.output_format == "json":
                output = {
                    "forecasts": [
                        round(f, args.precision) for f in result["forecasts"]
                    ],
                    "actuals": [round(a, args.precision) for a in result["actuals"]],
                    "rmse": round(result["rmse"], args.precision),
                    "mae": round(result["mae"], args.precision),
                    "metrics": {
                        key: (
                            None if value is None else round(value, args.precision + 4)
                        )
                        for key, value in result["metrics"].items()
                    },
                }
                print(json.dumps(output, indent=2))
            else:
                print("\n" + "=" * 60)
                print("BACKTEST RESULTS")
                print("=" * 60)
                print(f"\nHold-out period: last {args.backtest} observations")
                print(f"Method: {args.method}")
                print(f"\n{'Period':<8} {'Actual':>12} {'Forecast':>12} {'Error':>12}")
                print("-" * 60)
                for i, (actual, forecast) in enumerate(
                    zip(result["actuals"], result["forecasts"]), start=1
                ):
                    error = actual - forecast
                    print(
                        f"{i:<8} {actual:>12.{args.precision}f} {forecast:>12.{args.precision}f} {error:>12.{args.precision}f}"
                    )
                print("-" * 60)
                print(f"RMSE: {result['rmse']:.{args.precision}f}")
                print(f"MAE:  {result['mae']:.{args.precision}f}")
                for label, key, suffix in (
                    ("MAPE", "mape", "%"),
                    ("sMAPE", "smape", "%"),
                    ("MASE", "mase", ""),
                    ("Bias", "bias", ""),
                ):
                    value = result["metrics"][key]
                    shown = (
                        "n/a (undefined for this series)"
                        if value is None
                        else f"{value:.{args.precision}f}{suffix}"
                    )
                    print(f"{label + ':':<6}{shown}")
                print("=" * 60 + "\n")

            return 0

        # Fit model and forecast
        context = {
            "seasonal_period": seasonal_period,
            "seasonal_type": args.seasonal_type,
            "ma_window": args.ma_window,
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "seasonality_alpha": args.seasonality_alpha,
        }
        forecasts = forecast_with(args.method, data, args.periods, **context)

        if args.method == "simple":
            fitted, _ = simple_exponential_smoothing(data, args.alpha)
        elif args.method == "double":
            fitted, _, _ = double_exponential_smoothing(data, args.alpha, args.beta)
        elif args.method == "holt-winters":
            fitted, _, _, _ = holt_winters(
                data,
                args.alpha,
                args.beta,
                args.gamma,
                seasonal_period,
                args.seasonal_type,
                args.seasonality_alpha,
            )
        else:
            # The baselines carry no smoothing state, so their in-sample fit
            # is a one-step-ahead forecast rolled over the history.
            fitted = in_sample_forecasts(data, args.method, **context)

        # Calculate metrics and intervals. The leading residuals are dropped:
        # they measure the initialization settling in, not forecast accuracy.
        residuals = calculate_residuals(data, fitted)
        metrics = calculate_metrics(residuals)

        burn_in = model_burn_in(args.method, seasonal_period, args.ma_window)
        n_params = model_parameter_count(args.method, seasonal_period)

        sigma = residual_sigma(residuals, n_params=n_params, burn_in=burn_in)
        multipliers = horizon_std_multipliers(
            args.periods,
            args.method,
            args.alpha,
            args.beta,
            args.gamma,
            seasonal_period if seasonal_period is not None else 1,
        )
        intervals = prediction_intervals(forecasts, sigma, multipliers, args.confidence)

        # Report whether the seasonal term earned its place, so a Holt-Winters
        # run that forecast level and trend alone does not look unexplained.
        seasonality = None
        if args.method == "holt-winters":
            p_value = seasonality_p_value(data, seasonal_period, args.seasonal_type)
            seasonality = {
                "p_value": p_value,
                "detected": p_value <= args.seasonality_alpha,
            }

        # Output results
        output = format_output(
            data,
            fitted,
            forecasts,
            intervals,
            metrics,
            args.output_format,
            args.precision,
            args.confidence,
            seasonality,
        )
        print(output)

        return 0

    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
