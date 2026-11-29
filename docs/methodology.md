# Methodology and interpretation notes

## Provenance

- This implementation was reconstructed from the provided `combine.csv` and the co-authored Spring 2026 DS 3003 project report, *Forecasting Platform Adoption and Dynamics in the Creator Economy Using Search Interest Data*.
- Report authors: Aadi Jain, Devansh Bartwal, Muskaan Sahni, and Harkirat Singh.
- The original `Time_Series_Project (2).ipynb` was provided and is included as `notebooks/Time_Series_Project.ipynb`. To make it GitHub-friendly, saved cell outputs and execution counts were removed; its dataset path was made portable between repository-root and notebook-folder execution. The substantive analysis cells and original team attribution were preserved.
- `src/forecast.py` is a supplementary streamlined implementation, not a verbatim copy of the notebook. It evaluates the report's selected SARIMA specifications directly, whereas the notebook contains the original AIC grid search.
- The `results/reported_metrics.csv` records results from Table 9 of the report, not performance claims from an unverified new training run.

## Data cleaning

The CSV holds 266 rows, but four dates occur twice. Standardizing the column names (removing leading spaces), parsing `Time`, averaging duplicate Sundays, and validating the weekly grid gives 262 observations. Annual Google Trends SVI is normalized and relative, not actual platform adoption. Averaging duplicate dates is consistent with the report's descriptive statistics; without the original extraction notebook, the intended reason for those duplicate inputs is unknown.

## Experiment design

1. Sort the weekly data chronologically.
2. Reserve the final **26 weeks** as the only test set. Training is 2020-12-27 through 2025-06-29; holdout is 2025-07-06 through 2025-12-28.
3. For SARIMA, fit the project-report AIC-selected model specification for each platform to the training data only, forecasting 26 steps. The repository does **not** perform a new grid search.
4. For VAR, take first differences **on the training data**, fit VAR(3), forecast 26 increments, and cumulate against the last training-level observation. No test values are used to integrate the forecast.
5. Build two non-fitted comparators: the final training value repeated 26 times, and the training observations from the matching 26 weeks one year earlier.
6. Evaluate every method on identical dates using MAE, RMSE, and MAPE. Interpret MAPE cautiously for the small Kajabi SVI denominator.

The first-differencing decision is motivated by the report's ADF and KPSS tests. Raw-series tests were conflicting for Patreon and Kajabi; first differences were accepted as sufficiently stationary for VAR. The exploratory Granger tests in the original report measure **predictive precedence**, not economic causality.

## Reported model specifications

| Platform | Nonseasonal order | Seasonal order (period 52) |
| --- | --- | --- |
| Patreon | `(0,1,2)` | `(0,1,1,52)` |
| Substack | `(2,1,2)` | `(0,1,1,52)` |
| Kajabi | `(0,1,1)` | `(0,1,1,52)` |

The multivariate specification was VAR(3) on weekly first differences. SARIMA optimization may be slow and warning-prone with only five annual cycles. Re-estimated parameters and errors may differ from the original report depending on optimizer, initial-state treatment, and package versions.

## Research limitations

- **Search interest is not adoption.** SVI is not a direct measurement of subscribers, customers, retention, or revenue.
- **Relative normalization.** Trends indexes depend on term selection, geography, time window, and extraction. Direct between-platform SVI comparisons need care.
- **Small seasonal sample.** Roughly five repetitions of a 52-week pattern constrain the reliability of seasonal ARIMA.
- **Limited external context.** The models exclude launches, news events, advertising, product changes, and macroeconomic factors.
- **Structural break analysis.** The report compares changes in variance at a chosen mid-2023 midpoint. This is not a formal search for an unknown breakpoint.
- **Multiple comparisons.** Four of six reported Granger links had unadjusted p-values below 0.05. Interpret them exploratorily, particularly because the analysis did not report adjustment for testing multiple pairs.
- **No deployment claim.** This is a reproducible analysis and holdout experiment, not a production model service or real-time forecasting system.

## Sensible extensions

- Add rolling-origin backtesting to measure accuracy over multiple forecast origins.
- Add event and macroeconomic regressors to test incremental predictive value.
- Compare regularized global models or machine-learning regressors to seasonal naive, and disclose any extra feature-engineering.
- Re-test lagged relationships with multiplicity correction and sensitivity to specification choices.
