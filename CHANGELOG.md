# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.26.0] — 2026-12-31

### Added
- `hypergeo` reports the probability of exactly, at most, and at least `k` successes in a sample drawn without replacement (#18). Counts stay exact integers until the final division, so neither tail cancels. `hypergeo_pmf`, `hypergeo_cdf_le`, and `hypergeo_cdf_ge` are available from `src.utils.hypergeometric_distribution`

### Fixed
> **Upgrade note:** `anova --posthoc tukey` reports a different critical value (`q_crit`) when the within-group degrees of freedom are very small, and chi-square p-values change when the degrees of freedom are in the thousands or more. Significance markers based on `q_crit` or on those p-values should be recomputed.

- The iterative statistical kernels returned whatever value they had reached when they ran out of iterations, with no warning (#52)
  - The incomplete beta and gamma functions stopped at a fixed 200 iterations, but the number needed grows with the square root of the shape parameter. `chi2_sf(100000, 100000)` returned 0.684 against a true 0.499. The limit now scales with the input, and results match scipy to 1e-6 relative up to 10,000,000 degrees of freedom
  - `studentized_range_ppf`, which supplies the Tukey HSD critical value, never searched above q = 60 and returned 60 for anything larger: at df = 1, k = 3, alpha = 0.01 the true value is 135.04. The search range now expands as needed. It also uses the survival function instead of the CDF, whose upper tail was 7% off at that point
  - A calculation that still does not converge now raises `ValueError`, which the commands report on stderr with exit status 2. The same applies to a Tukey critical value above 1e7, reachable only at df = 1 with alpha below about 1e-7, where the tail integral is no longer accurate
- `linreg` completes every p-value and critical value before printing, so a failed calculation cannot leave a partial report

### Changed
- `gini_coefficient`, `lorenz_curve`, and `relative_mad` accept any sequence of numbers in their type signatures rather than only `list[float]`, so passing a `list[int]` type-checks (#49)

---

## [0.25.0] — 2026-12-12

### Added
- `forecast --select` evaluates every eligible model on held-out history and prints a ranked scoreboard with a recommendation (#72). The tool previously fit one user-chosen model at fixed smoothing parameters, which required already knowing both the right model and the right constants
  - Six new models, each a pure function of `(history, horizon)` and selectable as `--method`: `naive`, `seasonal-naive`, `drift`, `moving-average`, `trend-seasonal`, and `log-trend`. The three smoothing methods participate in selection on equal terms
  - MAPE, sMAPE, MASE, and signed bias alongside the existing MAE and RMSE. MASE is the default ranking metric: it is defined through zeros and negatives and reads as better or worse than the seasonal naive baseline. A metric undefined for a series is reported as `n/a` rather than silently replaced
  - `--rolling FOLDS` evaluates at successive cutoffs and averages. Measured over 200 noisy draws of one shape, it raised agreement on the winner from 64% to 100%; a single holdout scores each model on one arbitrary window
  - `--tune` fits α/β/γ by grid search on inner splits nested inside the evaluation, so the search never sees the data the model is scored on. **Off by default**, because measurement did not support it: it improved `simple` by 14% where the default α was badly wrong (median MAE 7.99 → 6.89 on a random walk, choosing α = 0.9) but made `double` worse (6.45 → 8.17), and three Holt-Winters parameters cannot be fitted against annual seasonality on 48 observations — that search is skipped and the defaults stand. A grid point must beat the defaults by 5% before it is adopted
  - The scoreboard states the margin over the runner-up and over the naive baseline, and says when that margin is small enough to be noise. JSON output carries every candidate's metrics, not only the winner's
  - Ties resolve to the simpler model, deterministically. Candidates that cannot run are excluded with a stated reason — too little history for the seasonal period, non-positive data for `log-trend`, a metric undefined for that candidate — rather than silently skipped
  - `--select` will not assume a seasonal period. `--seasonal-period` still defaults to 12 for a single seasonal `--method`, but in selection mode the seasonal candidates are excluded unless a period is given, since 12 is wrong for any series that is not monthly

### Fixed
> **Upgrade note:** `pearson` now reports different p-values than 0.24.1 did, and reaches the opposite significance decision for strong correlations on small samples. Any `pearson` p-value or significance verdict from an earlier version should be recomputed. `spearman`'s p-values are unchanged except in the far tail, where they were exactly `0.0`.

- `pearson`'s t-distribution kernel was the wrong distribution, so reported p-values and significance decisions were wrong on ordinary data (#68)
  - `t_cdf` returned the Cauchy CDF below df = 30 — correct only at df = 1 — and a normal approximation above it. The error was in the body of the distribution, not the tail: 23% relative at t = 1, df = 5; 29% at t = 2, df = 10; 33% at t = 1, df = 30. The reported case, r = 0.958 at n = 12, gave p = 0.185069 and "Not significant", against a true 9.5436e-07; it now matches `scipy.stats.pearsonr` to 1e-10 and rejects the null. The kernel is now evaluated from the incomplete-beta identity, exact at every df, and matches scipy to 1e-12 relative across the body
  - The df = 30/31 kernel switch also put a step in the reported p-value between adjacent degrees of freedom. Gone: `t_cdf(1.0, 30)` and `t_cdf(1.0, 31)` now differ by 1.3e-04, which is the real difference between those distributions
  - The old output was internally inconsistent — a Fisher-z confidence interval excluding zero printed directly beneath a "fail to reject H₀" verdict. A test now asserts the two agree
- Correlation p-values were formed as `1 - t_cdf(...)` in both tools and cancelled to exactly `0.0` in the far tail, the same defect as #59. Both now take the tail directly: `pearson` from the incomplete beta, `spearman` from scipy's survival function. `pearson` at r = 0.9999999, n = 42 returned `0.0` and now returns 1.3146e-135, matching scipy to 1e-10; `spearman` at r = 0.99999, n = 62 returned `0.0` and now matches scipy to 1e-12
- Both tools printed p-values in fixed point, so every strongly significant correlation rendered as `0.000000` — indistinguishable from a collapsed tail, and it would have hidden the corrected values above. Anything that would round away is now shown in scientific notation, and anything below the smallest normal double as `<2e-308`
- A perfect negative correlation reported a one-sided p-value of `0.0`, treating the far end of the opposite tail as evidence for a positive correlation. It now returns `1.0`
- `spearman`'s two-sided p-value could exceed 1 for a t-statistic just below zero, since it doubles a tail that is already above 0.5; it is now capped
- Added scipy oracle tests to both suites. The existing tests asserted edge cases and shapes rather than values — one of them asserted the normal approximation at df = 50 to 1e-6, pinning the defect in place — which is why a kernel that was the wrong distribution entirely passed them
- Releases produce no PEP 740 attestations, despite 0.24.1's notes saying otherwise. `uv publish` discovers and uploads `<dist>.publish.attestation` files but does not generate them, and nothing created them, so there were none to upload. PyPI's integrity endpoint returns no provenance for either 0.24.1 file. `publish.yml` now runs `astral-sh/attest-action` in the `publish` job, before the upload, where the OIDC identity PyPI already trusts is available to sign with
  - 0.24.0 and 0.24.1 cannot be fixed retroactively: PyPI uploads are immutable and attestations cannot be attached to files already published
  - The attestation step then failed on its first real run, before any attestation was produced. `attest-action` resolves its own dependencies with whatever uv is already on `PATH`, and the workflow installed 0.12.13 ahead of it — older than the 0.13.0 that introduced `require-build-hashes`, a key the action's own `[tool.uv]` sets. uv could not parse that key, discarded the surrounding settings table including `exclude-newer`, re-resolved against the live index, diverged from the action's committed lockfile, and aborted on `--locked`. Both uv pins in `publish.yml` are now 0.13.13

> **Upgrade note:** `pvalue` now reports different p-values than 0.24.1 did for every test, and reverses the decision in both directions: `--test t` was producing false positives on small samples, `--test binom-exact --sided greater` false positives from a negative p-value. Any `pvalue` result from an earlier version should be recomputed.

- `pvalue --test t` ran on a normal kernel, ignoring the degrees of freedom entirely (#69). The normal distribution is the df → ∞ limit of Student's t, so every p-value was understated: 81% low at n = 5, 63% at n = 10, 32% at n = 30, still 12% at n = 100. It now uses Student's t with n − 1 degrees of freedom and matches `scipy.stats.t` to 1e-10. The README's own documented example disagreed with the code the whole time — the tool printed `0.0679` where the README said `0.0783`, and the README was right. The output now states `df` too, since the p-value depends on it
- `pvalue --test binom-exact --sided greater` returned a **negative** p-value, which the CLI then reported as significant (#69). `1 - binomial_cdf_le(n, k - 1, p0)` subtracts a number near 1 and leaves only the rounding error of the sum: at n = 200, k = 180 it gave `-7.5e-14` against a true 1.1e-33. The upper tail is now summed directly from the same PMF terms — exact, and cheaper than the subtraction. At n = 500, k = 450 the reported 3.5e-14 becomes 7.9e-82
- `pvalue --test binom-exact --sided two` compared outcome probabilities against an **absolute** 1e-10 tolerance, so once the observed outcome was less likely than that, every outcome below the tolerance was swept into the sum. At n = 500, k = 450 it reported 3.9e-10 against a true 1.6e-81 — high by 71 orders of magnitude. The tolerance is now relative
- `pvalue --test chi2` used a Wilson-Hilferty approximation whose error dwarfed any cancellation: 30% at χ² = 20 (df 3), 4× at 40, 500× at 79, and exactly `0.0` by 100. It now uses the same regularized incomplete gamma as `chisq` and matches `scipy.stats.chi2` to 1e-12. `chi2_cdf_approx` is removed
- `pvalue --test z` formed its p-value as `2 * (1 - normal_cdf(|z|))`, exactly `0.0` from about z = 8.3 (#69). Taken from `erfc` directly, n = 5000, k = 3000 goes from `0.0` to 2.0885e-45
- `normal_cdf` was `0.5 * (1 + erf(z / √2))`, where `erf` reaches −1.0 in double precision around z = −8.3 and the addition cancels to exactly zero. The lower tail was dead across the whole range a `--sided less` test can reach — `normal_cdf(-9)` returned `0.0` for a true 1.1e-19. Now computed from `erfc`, which carries it to the floor of the double range
- `binomial_cdf_le` could return slightly more than 1 (1.0000000000000755 at n = 200, k = 180) from accumulated rounding, which `--sided less` reported as a p-value above 1. Clamped
- `pvalue` printed p-values in fixed point, so every strongly significant result rendered as `0.0000`, and the negative one as `-0.0000`. Anything that would round away is now shown in scientific notation, and anything below the smallest normal double as `<2e-308`
- Added scipy oracle tests across all four tests and every sidedness, a blanket check that no p-value escapes [0, 1], and far-tail checks at relative tolerance. The previous suite asserted edge cases, shapes and monotonicity but never a value, which is why a t-test on the wrong distribution and a negative probability both passed it
- `forecast --backtest` dispatched on method with an `else` branch that meant Holt-Winters, so backtesting any other method would have silently backtested Holt-Winters instead. Every path -- CLI, backtest, selection -- now routes through one dispatch function. `horizon_std_multipliers` had the same shape and now raises for an unknown method rather than applying the Holt-Winters variance expression to it
- `forecast --data` with more than about 255 characters of inline values failed with `Unexpected error: [Errno 63] File name too long`. `Path.exists()` raises `ENAMETOOLONG` past the filesystem's name limit, and the result was that any inline series longer than roughly 32 monthly observations could not be passed at all. A value containing a comma is now never probed on disk
- A non-finite observation propagated silently: every metric became NaN and the scoreboard then *sorted* on NaN, whose comparisons are all false, so the ranking was whatever order the candidates were built in. `load_data` and `select_model` now reject NaN and infinity with the offending position
- One of the existing forecast test classes was named `TestMetrics`, the same name as an earlier class in the file, so the later definition shadowed the earlier one and those tests were never collected. Renamed

### Changed
- The t-distribution kernel added in #68 moved from `pearson_correlation` into `anova` as `t_sf`, alongside the incomplete beta it is built from. `pearson_correlation` and `probability_values` both import it rather than keeping their own copies — the same consolidation #59 applied to `f_sf`
- Prediction intervals now grow at a rate matched to each model: flat for the level models (`moving-average`, `trend-seasonal`, `log-trend`), `sqrt(h)` for the random-walk models (`naive`, `drift`), and stepping once per complete season for `seasonal-naive`, instead of one shared expression
- `forecast --backtest` reports MAPE, sMAPE, MASE, and bias in addition to RMSE and MAE, so one run is enough to compare a method against a baseline on a scale-free measure
- `ruff` is now a pinned dev dependency (`==0.16.1`), matching the `rev` of the ruff hook in `.pre-commit-config.yaml`. It was absent from the project entirely, so `uv run ruff` fell through to whatever version was on `PATH`; a local 0.15.13 disagreed with the hook's 0.16.1 about formatting one file, which reads as spurious drift in an unrelated file. Markdown is also excluded from ruff's scope, since from 0.16 the CLI formats Python blocks inside Markdown while the hook matches Python files only -- running the formatter locally rewrote README code samples the hook never checks

---

## [0.24.1] — 2026-12-03

### Fixed
> **Upgrade note:** `anova`, `chisq`, and `linreg` now report different p-values than 0.24.0 did for strongly significant results. The previous values were exactly `0.0`, or carried fewer correct digits than were printed. Any p-value below about 1e-16 read off an earlier run should be recomputed.

- Upper-tail p-values were computed as `1 - cdf` and cancelled to exactly `0.0` in the far tail (#59)
  - `anova`'s `f_sf` returned `0.0` from about F = 412 on (2, 20) df, where the true p-value is 5.6e-17, and lost digits well before that. The reported case — three tight groups centred on 10, 20, and 30 — printed `"p_value": 0.0` where the true value is 5.66e-23. Now evaluated from `I_{df2/(df2 + df1·f)}(df2/2, df1/2)` directly, matching scipy to 1e-13 relative down to 1e-35
  - The studentized range tail behind Tukey HSD returned `0.0` from about q = 34 at k = 4, df = 20, so every pairwise comparison between clearly separated groups reported `0.0`. Now mixes the known-variance range *tail* over the distribution of S/σ instead of subtracting its CDF from 1. Two further changes were needed for that to hold up: Φ is evaluated with `erfc`, since `0.5·(1 + erf(z/√2))` returns 0 for Φ(-27) ≈ 1e-160, and both quadrature windows now follow the mode of the integrand, which moves far from the centre of the old fixed windows once q is large
  - `chisq`'s `chi2_sf` returned `0.0` from about x = 79 on 3 df. Now taken from the upper incomplete gamma directly — the continued fraction already computes Q(a, x), so the tail no longer passes through a subtraction — and matches scipy to 1e-14 relative down to 1e-218
  - `linreg`'s two reported p-values both cancelled: the F-test p-value as `1 - f_cdf`, exactly `0.0` from about F = 291 on (1, 30) df, and the coefficient p-values twice over, since `t_cdf` itself forms `1 - tail`, exactly `0.0` from about t = 16.6 on 30 df. Added `f_sf` and `t_sf` in direct form and moved both callers onto them; `f_cdf` and `t_cdf` are unchanged and still serve `inverse_t_cdf`
  - Added far-tail oracle tests to all three modules. The existing oracle tests compared against scipy at *absolute* tolerance, which any implementation returning `0.0` passes once the true value drops below 1e-16 — which is why none of them caught this. The studentized range is checked against an exact identity instead of scipy: for k = 2 the range is √2·|T|, so its tail is a two-sided t p-value, and scipy's own `studentized_range` integration floors out near 1e-15

- `forecast` folded the trend into Holt-Winters' seasonal indices, and prediction intervals ignored the requested confidence level (#73)
  - Holt-Winters initialized its level from the first cycle but each seasonal index from an average over the whole sample, so the difference between the two — the trend accumulated over the series — was assigned to the season. On a noiseless straight line with no seasonality at all, the additive indices came out as `[65, 75, ... 175]` summing to 1440 instead of zero, and the 12-period forecast ran 11.9% (additive) or 17.2% (multiplicative) below a line the model should reproduce exactly. Indices are now measured against a trend estimate at each observation, built from a centered moving average and extended to the ends of the series, then normalized so additive indices sum to zero and multiplicative indices average to one. A noiseless line, and a noiseless line plus a seasonal pattern, are now both reproduced to 6e-14
  - Holt's method had the same defect in miniature: level started at `data[0]` while the recursion treats it as the value one step earlier, so the first fitted value sat a full period ahead of the first observation. Level and trend now come from a least-squares line, which also removes a transient that inflated the error estimate — taking the trend from `data[1] - data[0]` set it from two noisy points, and that error decays only over roughly `1 / (alpha * beta)` periods
  - `--confidence` was looked up in a four-entry table that silently returned z = 1.960 for anything absent, so `--confidence 0.85` and `--confidence 0.50` both printed the 95% interval. The quantile is now computed, any level in (0, 1) is accepted, and the level is echoed in the table header and in JSON output
  - Interval width was the standard deviation of in-sample residuals scaled by `sqrt(h)` for every method. `sqrt(h)` is the growth rate for a random walk alone: at the shipped defaults it was too wide for Holt's method (99.5% of actuals fell inside a nominal 95% interval), and at `--alpha 0.8 --beta 0.3` too narrow (78.5%). Width now uses the variance expression for the chosen method, over an error estimate corrected for fitted parameters and for the burn-in while the recursion settles. Simulated coverage is 94.3% / 95.1% / 93.1% for simple, double, and Holt-Winters against a nominal 95%
  - Holt-Winters now screens for seasonality before estimating indices at all, since correct indices fitted to a series that has no seasonality are still noise, and with only a few cycles to average they persist into the forecast. A one-way ANOVA across the seasonal phases of the detrended series supplies the test, reusing `anova`'s `f_sf`; the verdict and p-value are reported, and `--seasonality-alpha` sets the threshold (`1` always estimates indices, `0` never does)
  - Median error over 200 simulated histories per series shape, against the behavior being replaced: -2.4% on a trending seasonal series, -15.2% where the seasonal shape changes mid-history, -2.3% on persistent level shifts with no seasonality, -7.1% on a noisy drifting series, and +2.1% on stable seasonality with a weak trend. The screen fires on 100% of the genuinely seasonal shapes and 5-6% of the non-seasonal ones, matching the false-positive rate its threshold implies. See #72 for selecting the model itself rather than fixing it in advance
  - Added tests pinning the exact properties: indices that sum to zero, noiseless series reproduced exactly, each confidence level producing a distinct width, and simulated interval coverage near its nominal level. The previous seasonal fixture was a trendless repeating series, where this defect cancels exactly, and asserted only that multiplicative indices averaged between 0.5 and 1.5
- Reported p-values are no longer rounded away by the table formatters. Fixed-point output printed every strongly significant result as `0.0000` — indistinguishable from the collapse above, and it left the CLI showing 0 for a p-value that is now computed correctly. `anova`, `chisq`, and `linreg` switch to scientific notation for any p-value that would round to zero, so the reported case now prints `5.6627e-23` where it printed `0.0000`. JSON output is unchanged and still carries the raw float
- Documented the one floor that does exist. Below the smallest normal double (~2e-308) a tail either underflows to zero or lands among the denormals, where the significand has already lost digits; both are now shown as `<2e-308` rather than as `0.0000`, and each survival function's docstring says that a returned `0.0` means "smaller than double precision can represent", not "impossible". This is a representation limit, not a tolerance: the direct forms carry bounded *relative* error (~1e-13, set by the kernels' `_EPS`), so every digit printed above that floor is real

### Changed
- `multiple_regression` imports `f_sf` from `anova` instead of defining its own copy. The duplicate was already in the direct form while the ANOVA original still subtracted from 1, so the two disagreed by everything once the tail passed 1e-16
- Releases now publish to PyPI through Trusted Publishing (OIDC) instead of a stored API token
  - `publish.yml` split into `build` and `publish` jobs. Only `publish` can mint an OIDC token, and it runs no project or build-backend code — it uploads the files `build` produced. The workflow's default permissions are now empty, with each job granted only what it needs
  - The `publish` job runs in a `pypi` environment that requires manual approval, so a tagged release builds and then waits rather than uploading on its own
  - Actions in `publish.yml` pinned to commit hashes rather than movable tags, and upgraded: `checkout` v4 → v7.0.1, `setup-uv` v3 → v10.1.0. `setup-python` dropped, since uv provides its own interpreter
  - Added a guard that fails the build when the pushed tag disagrees with the version in `pyproject.toml`
  - ~~PEP 740 attestations are now published alongside the distributions, which `uv publish` uploads by default under trusted publishing~~ — this was incorrect and no attestations were produced for 0.24.1; `uv publish` uploads attestations but does not create them. Corrected in [Unreleased]
- The 72-hour dependency cooling-off moved from Renovate into uv itself: `[tool.uv] exclude-newer = "3 days"` in `pyproject.toml` (#53)
  - Enforced wherever uv resolves, not only in bot PRs, and it also governs the unpinned `hatchling` that `uv build` fetches in the publish job, which no lockfile covers
  - `renovate.json` removed. It never took effect, since the Renovate app was never installed. pre-commit `rev` pins stay on the manual 72-hour rule documented in `.pre-commit-config.yaml`
  - uv pinned `0.9.5` → `0.12.13` in both workflows, and `required-version = ">=0.11.8"` added, the first release that writes relative cutoffs to `uv.lock` without churn. A uv older than 0.9.17 cannot parse the setting and skips all of `[tool.uv]` with only a warning, so upgrade uv locally
  - CI now runs `uv sync --locked --dev`, failing on a stale `uv.lock` instead of silently re-resolving it

---

## [0.24.0] — 2026-08-23

### Added
- Multiple linear regression tool (`mlreg`) — OLS across several predictors with coefficient estimates, standard errors, t-statistics, p-values, and confidence intervals (#3)
  - Predictions carry both interval kinds: a confidence interval for the mean response and the always-wider prediction interval for a single new observation
  - Model fit reports R², adjusted R², residual standard error, and the overall F-test; `--vif` adds variance inflation factors, flagging any predictor above 10
  - The overall p-value is evaluated from the incomplete-beta tail directly instead of as `1 - cdf`, which cancels to exactly 0 for a strongly significant model where the true value is near 1e-35
  - Collinear or constant predictors and a constant response are rejected with a named error rather than producing unidentified coefficients or a negative F-statistic
  - Verified against numpy and scipy oracles: coefficients, standard errors, R², and both interval kinds to 1e-10 or better
- Binary logistic regression tool (`logreg`) — Newton-Raphson (IRLS) fit reporting coefficients as log-odds and odds ratios, with Wald standard errors, z-statistics, p-values, and confidence intervals (#10)
  - Model fit: log-likelihood against the intercept-only null, McFadden pseudo-R², AIC, and BIC; classification: confusion matrix with accuracy, precision, recall, and F1 at a configurable `--threshold`
  - Standard errors come from the exact inverse observed information rather than a quasi-Newton approximation, verified against a numerical Hessian to 1e-9 and the coefficients against a scipy optimiser to 1e-8
  - Degenerate fits raise instead of returning quietly: perfectly separable classes have no finite MLE and are reported as such, and a non-converged run raises rather than handing back the last iterate
  - `--predict-file` scores new observations; any two distinct target values are accepted, not just 0/1
- Slope-intercept line tool (`slopeint`) — construct a line from two points, point-slope, or standard form `Ax + By = C`, and report it in every representation (#55)
  - Standard form is normalised to primitive integer coefficients through exact rational arithmetic (`fractions.Fraction`), so `y = 1.8x + 32` reports as `9x - 5y = -160` rather than as rounded floats
  - Evaluates y at an x, solves x for a y, intersects a second line, projects a point onto the line with the perpendicular distance and the closest point, and emits the perpendicular or parallel line through a point
  - Degenerate cases are named rather than returned as infinities: a vertical line reports having no slope-intercept form, a horizontal line reports that solving for x has no answer, and parallel lines are distinguished from coincident ones
  - Complements `linreg`, which estimates a line from noisy data; `slopeint` operates on an exact, known one

### Fixed
> **Upgrade note:** `linreg` now reports different p-values and interval bounds than 0.23.0 did. The previous values were wrong, not merely less precise; confidence and prediction intervals in particular were materially too narrow. Any result carried forward from an earlier version should be recomputed.

- `linreg` distribution kernels were producing wrong p-values and interval bounds (issue #59)
  - `incomplete_beta` seeded its continued fraction at `d = 0`, dropping the leading term of the Lentz recurrence. It returned 0.2285 for `I_0.4(2,3)` against a true 0.5248, and the error reached every t- and F-based p-value in the module. Now seeded at `d = 1 / (1 - (a+b)x/(a+1))` and agrees with `scipy.special.betainc` to 1e-9
  - `t_cdf` substituted a normal approximation above `df = 30`, capping accuracy at ~3e-3 relative and putting a visible step in the reported p-value at the df 30/31 boundary. Now exact at every df
  - `inverse_t_cdf` used a third-order Cornish-Fisher expansion below `df = 30` and a normal quantile above it, off by 18% at df=5, p=0.975 and 29% at p=0.995. This is the t-critical value behind every confidence and prediction interval `linreg` prints, so those bounds were materially too narrow — at df=5 the 95% critical value was 1.9837 where the true value is 2.5706. Now obtained by bisecting the exact CDF, matching scipy to 1e-8
  - `f_cdf` was computed as `1 - I_x(...)`, and its caller then subtracted that from 1 again, losing significant digits twice. Now evaluated in direct form
  - Added scipy oracle tests across all four kernels. The previous tests asserted only edge cases and the *shape* of the large-df shortcut, which is why a continued fraction seeded incorrectly passed everything

### Removed
- `standard_normal_cdf` and `inverse_normal_cdf` from `src.utils.linear_regression`, unused once the normal-approximation shortcuts were dropped. Neither was part of the module's documented surface; equivalents remain in `pearson_correlation` and `normal_gaussian`

---

## [0.23.0] — 2026-08-18

### Added
- Break-even analysis tool (`breakeven`) — cost-volume-profit analysis reporting break-even units and revenue, contribution margin and margin ratio, target-profit volume, and margin of safety (#14)
  - `--sweep MIN MAX STEP` appends a profit/loss table across a unit range; `--chart` renders that column as a text bar chart with losses left of the break-even axis and profits right of it, so the crossing is visible without a plotting dependency
  - `--format` supports `table`, `json`, and `csv`
- Information entropy tool (`entropy`) — Shannon entropy, KL divergence, cross-entropy, mutual information, and conditional entropy in bits, nats, or hartleys (#32)
  - Input vectors are normalized to sum to 1, so raw counts are accepted alongside probabilities
  - The entropy report names the maximum entropy for that number of outcomes and the resulting efficiency; the divergence report adds the reverse KL, since D(P‖Q) is asymmetric, and reports it as infinite rather than failing when the reverse direction is undefined
- Weibull distribution tool (`weibull`) — PDF, CDF, survival, hazard, quantile, mean, median, and variance for Weibull(k, λ) (#34)
  - Names the failure mode implied by the shape parameter: infant mortality (k<1), constant hazard (k=1), or wear-out (k>1)
  - The hazard rate uses the closed form rather than f(x)/S(x), so it stays finite in the far tail where that ratio would divide zero by zero; moments go through `math.lgamma` so large parameters do not overflow
- Discount rate tool (`discount`) — real and nominal rates via the Fisher equation, discount factors, present value of a lump sum, and nominal and inflation-adjusted NPV (#42)
  - Supplying either `--nominal` or `--real` (the latter with `--inflation`) derives the other
  - Reports the discounted payback period, interpolated within the period where cumulative discounted cash flow crosses zero

---

## [0.22.0] — 2026-08-07

### Added
- Life in weeks tool (`life`) — renders a human life as an ANSI grid of weeks, months, or years against a nominal 90-year lifespan, color-coded elapsed vs remaining (#46, #48)
  - Cells are discrete shape glyphs (`■` lived, `□` remaining) grouped into quarters with a blank line between decades, so individual units stay countable instead of merging into a solid bar
  - `--reference` renders "The Life of a Typical American": the same grid shaded by life phase, each phase with its own silhouette (`● ▲ ■ ◆ ○`) and `★` milestone markers, from cited US averages (Census, CDC/NCHS, Gallup)
  - `--as-of` accepts an explicit date so output is deterministic and what-if dates can be projected; `--group` overrides the per-mode group size; `--lifespan`, `--mode`, `--no-color`, and `--format json` round out the interface
  - Honors the `NO_COLOR` environment variable and disables color automatically when stdout is not a TTY

### Changed
- Test suite runtime cut from 8.81s to 2.75s across 1288 tests by switching the coverage backend to `sys.monitoring` (`core = "sysmon"`), since `--cov` runs on every invocation via `addopts` (#50)
- ruff pre-commit hook updated `v0.6.4` → `v0.16.1`, and `id: ruff` → `id: ruff-check` (the bare id is a deprecated alias as of 0.16)
- Lint rule set now pinned explicitly as `select = ["E4", "E7", "E9", "F", "I"]` in `pyproject.toml`, so a ruff upgrade cannot silently widen what is enforced
- Dependency updates gated behind a 72-hour cooling-off period via a new `renovate.json` (`minimumReleaseAge`, `internalChecksFilter: "strict"`) as a supply-chain safeguard
- `_use_color` in `life_in_weeks` now types its `stream` parameter as `object`, matching the `getattr`-with-fallback TTY check that accepts any value

### Removed
- Test-only `_test_force_tiny` parameter from `incomplete_beta` in `linear_regression`; the continued-fraction floor is now the module constant `_TINY`, reachable from tests by monkeypatch without a flag in the production signature
- Unreachable numpy fallback branches and the always-true `HAS_NUMPY` constant from `monte_carlo`, along with the `pragma: no cover` directives that had been holding the dead code at 100% coverage

### Fixed
- `test_incomplete_beta_lentz_floor_guards_hit` asserted only that the result was finite, which held whether or not the four Lentz guards existed — the test passed with all four deleted. It now pins the clamped value, so any change to a guard fails it
- Replaced a `try/except: pass` test in `linear_regression` that could not fail with one asserting finite, in-range results for subnormal parameters
- Type-narrowing errors at 41 `validate()` assertion sites across six test files, where `str | None` was passed directly to the `in` operator

---

## [0.21.0] — 2026-07-05

### Added
- Geometric distribution tool (`geometric`) — PMF, CDF, survival, mean, and variance for the number of trials until the first success
- Chi-square test calculator (`chisq`) — goodness-of-fit and independence (contingency table) tests with per-cell contributions; exact CDF via a regularised incomplete gamma function
- One-way ANOVA tool (`anova`) — F-test via a regularised incomplete beta function, with Tukey HSD and Bonferroni-corrected pairwise post-hoc comparisons; Tukey HSD uses the studentized range distribution computed via nested numerical integration

---

## [0.20.0] — 2026-06-30

### Added
- Subnet mask calculator (`subnet`) — network address, broadcast address, first/last usable IP, subnet mask, host count, and classful network count from an IPv4 address with optional CIDR notation

---

## [0.19.1] — 2026-06-17

### Changed
- Improved `crt --help` output: expanded description shows the full congruence system; `--solve` metavar changed to `A N` and help text explicitly names the remainder (residue) and modulus (divisor) in each pair; epilog examples annotated with `remainder=` / `mod=` labels and expected output
- Updated README `crt` section: `--solve` option row names each position; added blockquote clarifying pair order with minimal inline examples

---

## [0.19.0] — 2026-06-12

### Added
- Sigmoid function tool (`sigmoid`) — σ(x), derivative, inverse logit, and Unicode sparkline
- Euler's number tool (`euler`) — limit convergence, e^x Taylor series, ln(x) series, Euler's identity, and Euler-Mascheroni constant
- Gini coefficient tool (`gini`) — inequality measurement from raw data, weighted samples, grouped shares, Lorenz curve, and multi-dataset comparison
- Sunzi's Theorem tool (`crt`) — simultaneous congruence solver supporting coprime and non-coprime moduli

---

## [0.18.0] — 2026-05-11

### Added
- Jevons Paradox model (`jevons`) — efficiency-induced demand rebound simulation
- T-test tool (`ttest`) — one-sample and two-sample hypothesis testing
- Monte Carlo simulator expanded to 9 experiments: added `power`, `permutation`, `bayes`, `season`, and `linboot`

---

## [0.17.0] — 2026-05-03

### Added
- Z-score calculator (`zscore`) — standardized score with optional lookup

### Removed
- Cleaned up unused dependencies

---

## [0.16.0] — 2026-04-19

### Added
- Confidence intervals tool (`confint`) — mean confidence intervals from sample data
- P-value tool (`pvalue`) — one- and two-tailed probability values

---

## [0.15.2] — 2026-04-05

### Fixed
- Patch version bump following Collatz refinements

## [0.15.1] — 2026-04-05

### Changed
- Collatz conjecture (`collatz`) updated to include step-by-step sequence tracing
- Refined associated tests

## [0.15.0] — 2026-04-04

### Added
- Bootstrap confidence intervals (`bootci`) — resampling-based interval estimation
- Collatz conjecture (`collatz`) — sequence length and path visualization
- Time series forecaster (`forecast`) — trend/seasonal decomposition and projection

---

## [0.14.0] — 2026-03-28

### Added
- Bootstrap confidence intervals (`bootci`) — initial implementation

---

## [0.13.0] — 2026-03-26

### Added
- Prime number utilities (`prime`) — primality test, factorization, nth prime

---

## [0.12.0] — 2026-03-22

### Added
- Spearman rank correlation (`spearman`) — non-parametric monotonic relationship test

---

## [0.11.0] — 2026-03-21

### Added
- Sample size calculator (`sample`) — minimum n for margin of error / power targets

---

## [0.10.0] — 2026-03-19

### Added
- Linear regression (`linreg`) — OLS with slope, intercept, and R² output

---

## [0.9.1] — 2026-03-17

### Fixed
- Resolved integer overflow error in probability calculations; updated tests and docs

## [0.9.0] — 2026-03-16

### Added
- Pearson correlation coefficient (`pearson`) — linear relationship strength and direction

---

## [0.8.0] — 2026-03-15

### Added
- Pythagorean win record (`pythag`) — expected W-L from runs/points scored and allowed

---

## [0.7.3] — 2026-03-14

### Changed
- Minor internal updates

## [0.7.2] — 2026-03-14

### Changed
- Added Codecov token to CI workflow

## [0.7.1] — 2026-03-14

### Fixed
- Patch version bump

## [0.7.0] — 2026-03-14

### Added
- Bayes theorem calculator (`bayes`) — prior/likelihood/posterior probability
- Binomial distribution bar chart output

---

## [0.6.0] — 2026-03-12

### Added
- Expected value calculator (`expected`) — weighted outcome average
- Normal distribution tool (`normal`) — PDF/CDF with z-score lookup

---

## [0.5.2] — 2026-03-11

### Changed
- Added code coverage reporting (pytest-cov + Codecov integration)

## [0.5.1] — 2026-03-11

### Changed
- Installed pre-commit hooks; minor project maintenance

## [0.5.0] — 2026-03-10

### Added
- Monte Carlo simulator (`simulate`) — initial support for `binomial`, `birthday`, `streak`, and `poisson` experiments
- Streak probability tool (`streak`) — consecutive event probability over N trials

---

## [0.4.1] — 2026-03-08

### Fixed
- Version bump patch

## [0.4.0] — 2026-03-08

### Added
- Poisson distribution tool (`poisson`) — event rate / arrival probability

---

## [0.3.1] — 2026-03-05

### Changed
- README updates

## [0.3.0] — 2026-03-05

### Added
- Birthday problem tool (`birthday`) — collision probability for a group of size n

---

## [0.2.1] — 2026-03-05

### Changed
- README updates

## [0.2.0] — 2026-03-04

### Added
- Binomial distribution tool (`binom`) — n/k/p probability calculator with optional chart

---

## [0.1.8] — 2026-03-04

### Fixed
- CI publish workflow: use `--token` flag instead of `--username`/`--password`

## [0.1.7] — 2026-03-04

### Fixed
- Version bump

## [0.1.6] — 2026-03-04

### Changed
- Stabilized CI workflows; prepared PyPI publish pipeline

## [0.1.5] — 2026-03-04

### Fixed
- GitHub Actions: replaced `uv python install` with standard `setup-python` action

## [0.1.4] — 2026-03-04

### Fixed
- Publish workflow corrected for PyPI upload URL

## [0.1.3] — 2026-03-04

### Fixed
- Additional publish workflow corrections

## [0.1.2] — 2026-03-04

### Fixed
- GitHub Actions: corrected pytest configuration in test workflow

## [0.1.1] — 2026-03-04

### Fixed
- Entry point and import path corrections for installed package

## [0.1.0] — 2026-03-04

### Added
- Initial release: project scaffold, GitHub Actions CI/CD, PyPI packaging via Hatchling
- `uv` as package manager and build tool
