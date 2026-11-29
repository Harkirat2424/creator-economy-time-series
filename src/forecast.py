"""Reproducible holdout evaluation for Google Trends creator-economy data.

This script implements the model choices described in the original course report.
The original team notebook is preserved separately in notebooks/.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PLATFORMS = ("Patreon", "Substack", "Kajabi")
PALETTE = {"Patreon": "#E64152", "Substack": "#F28A3F", "Kajabi": "#4474D9"}
SARIMA_SPEC = {
    "Patreon": ((0, 1, 2), (0, 1, 1, 52)),
    "Substack": ((2, 1, 2), (0, 1, 1, 52)),
    "Kajabi": ((0, 1, 1), (0, 1, 1, 52)),
}
DEFAULT_CSV = Path(__file__).resolve().parents[1] / "data" / "combine.csv"


def load_weekly(path: Path) -> pd.DataFrame:
    """Parse, average duplicate Sundays, and verify a complete weekly index."""
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.replace('"', "", regex=False)
    expected = {"Time", *PLATFORMS}
    if set(frame.columns) != expected:
        raise ValueError(f"Expected columns {sorted(expected)}; found {list(frame.columns)}")

    frame["Time"] = pd.to_datetime(frame["Time"], errors="raise")
    for platform in PLATFORMS:
        frame[platform] = pd.to_numeric(frame[platform], errors="raise")
    if frame.isna().any().any():
        raise ValueError("Input CSV contains missing values")

    frame = frame.set_index("Time").sort_index()
    if not (frame.index.dayofweek == 6).all():
        raise ValueError("Expected Sunday-dated weekly observations")
    weekly = frame.resample("W-SUN").mean().loc[:, list(PLATFORMS)]
    if weekly.isna().any().any():
        raise ValueError("Missing Sundays in the weekly date range")
    if len(weekly) < 78:
        raise ValueError("Need more than 52 seasonal weeks plus 26 holdout weeks")
    return weekly


def split_holdout(weekly: pd.DataFrame, horizon: int = 26) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(weekly) <= horizon + 52:
        raise ValueError("Insufficient data for annual seasonal-naive comparison")
    return weekly.iloc[:-horizon].copy(), weekly.iloc[-horizon:].copy()


def baseline_forecasts(train: pd.DataFrame, horizon: int) -> dict[str, pd.DataFrame]:
    index = pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")
    naive = pd.DataFrame(
        np.repeat(train.iloc[[-1]].to_numpy(), horizon, axis=0),
        index=index,
        columns=list(PLATFORMS),
    )
    season = train.iloc[-52:].to_numpy()
    seasonal = pd.DataFrame(
        season[np.arange(horizon) % 52], index=index, columns=list(PLATFORMS)
    )
    return {"Naive": naive, "Seasonal naive": seasonal}


def model_forecasts(
    train: pd.DataFrame, horizon: int, *, skip_sarima: bool = False
) -> dict[str, pd.DataFrame]:
    try:
        from statsmodels.tsa.api import VAR
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError as error:
        raise SystemExit(
            "Missing statsmodels. Run `pip install -r requirements.txt` "
            "or pass --baselines-only."
        ) from error

    index = pd.date_range(train.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")
    increments = train.diff().dropna()
    fitted_var = VAR(increments).fit(3)
    forecast_diff = fitted_var.forecast(increments.to_numpy()[-3:], steps=horizon)
    var_level = np.cumsum(forecast_diff, axis=0) + train.iloc[-1].to_numpy()
    forecasts = {"VAR(3)": pd.DataFrame(var_level, index=index, columns=list(PLATFORMS))}

    if not skip_sarima:
        seasonal_predictions = {}
        for platform in PLATFORMS:
            order, seasonal_order = SARIMA_SPEC[platform]
            print(f"Fitting {platform} SARIMA{order} × {seasonal_order} ...", flush=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SARIMAX(
                    train[platform], order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=True, enforce_invertibility=True,
                ).fit(disp=False, maxiter=500, method="lbfgs")
            if not fit.mle_retvals.get("converged", False):
                warnings.warn(f"{platform} SARIMA optimizer did not report convergence")
            seasonal_predictions[platform] = fit.forecast(steps=horizon).to_numpy()
        forecasts["SARIMA"] = pd.DataFrame(seasonal_predictions, index=index)

    return forecasts


def measure(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    true, pred = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if true.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Nonfinite or misaligned forecast")
    residual = true - pred
    nonzero = true != 0
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mape_pct": float(np.mean(np.abs(residual[nonzero] / true[nonzero])) * 100)
        if nonzero.any() else float("nan"),
    }


def save_figures(
    weekly: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    forecasts: dict[str, pd.DataFrame],
    figure_dir: Path,
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "#FAFBFF",
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.labelcolor": "#3A4356", "text.color": "#1C2840",
        "grid.color": "#E6EAF2", "grid.alpha": 0.9,
    })

    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True, layout="constrained")
    for ax, platform in zip(axs, PLATFORMS):
        ax.plot(weekly.index, weekly[platform], color=PALETTE[platform], lw=1.6)
        ax.plot(weekly.index, weekly[platform].rolling(12).mean(),
                color="#17243F", lw=2.0, label="12-week average")
        ax.text(0.01, 0.84, platform, transform=ax.transAxes, weight="bold", fontsize=12)
        ax.set_ylabel("SVI")
        ax.grid(axis="y")
    axs[0].legend(loc="upper right", frameon=False)
    axs[-1].set_xlabel("Week")
    fig.suptitle("Five years of creator-platform search interest", weight="bold", fontsize=16)
    fig.savefig(figure_dir / "platform_trends.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax, platform in zip(axs, PLATFORMS):
        ax.plot(weekly.index, weekly[platform], color=PALETTE[platform], lw=1.6)
        ax.axvspan(test.index[0], test.index[-1], alpha=0.11, color="#5176C7")
        ax.axvline(test.index[0], ls="--", lw=1.2, color="#5176C7")
        ax.set_ylabel(f"{platform} SVI")
        ax.grid(axis="y")
    axs[-1].set_xlabel("Week")
    fig.suptitle("Chronological split: 236 training weeks / 26 holdout weeks", weight="bold", fontsize=15)
    fig.savefig(figure_dir / "holdout_split.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(3, 1, figsize=(12, 9), sharex=True, layout="constrained")
    line_styles = ["--", ":", "-.", (0, (5, 2))]
    for ax, platform in zip(axs, PLATFORMS):
        ax.plot(test.index, test[platform], color="#141D31", lw=2.2, label="Actual")
        for (name, frame), style in zip(forecasts.items(), line_styles):
            ax.plot(test.index, frame[platform], ls=style, lw=1.8, label=name)
        ax.text(0.01, 0.88, platform, transform=ax.transAxes, weight="bold", fontsize=12)
        ax.grid(axis="y")
        ax.set_ylabel("SVI")
    axs[0].legend(frameon=False, ncol=3, loc="upper right")
    axs[-1].set_xlabel("Holdout week")
    fig.suptitle("Forecasts vs. unseen test observations", weight="bold", fontsize=15)
    fig.savefig(figure_dir / "forecast_comparison.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--baselines-only", action="store_true", help="No statsmodels needed")
    parser.add_argument("--skip-sarima", action="store_true", help="Run VAR and baselines")
    args = parser.parse_args()

    weekly = load_weekly(args.data)
    train, test = split_holdout(weekly)
    predictions = baseline_forecasts(train, len(test))
    if not args.baselines_only:
        predictions.update(model_forecasts(train, len(test), skip_sarima=args.skip_sarima))

    args.output.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(args.output / "cleaned_weekly.csv", index_label="Time")
    all_predictions = []
    evaluation = []
    for name, predicted in predictions.items():
        if not predicted.index.equals(test.index):
            raise ValueError(f"Forecast from {name} is misaligned with test dates")
        for platform in PLATFORMS:
            evaluation.append({
                "platform": platform, "model": name,
                **measure(test[platform].to_numpy(), predicted[platform].to_numpy()),
            })
            for date, value in predicted[platform].items():
                all_predictions.append({
                    "Time": date.date().isoformat(), "platform": platform,
                    "model": name, "forecast_svi": float(value),
                    "actual_svi": float(test.loc[date, platform]),
                })
    pd.DataFrame(evaluation).to_csv(args.output / "metrics.csv", index=False)
    pd.DataFrame(all_predictions).to_csv(args.output / "forecasts.csv", index=False)
    save_figures(weekly, train, test, predictions, args.output / "figures")
    print(f"Loaded {len(weekly)} weekly observations. Train={len(train)}, test={len(test)}.")
    print(pd.DataFrame(evaluation).round(2).to_string(index=False))
    print(f"Results saved under {args.output.resolve()}")


if __name__ == "__main__":
    main()
