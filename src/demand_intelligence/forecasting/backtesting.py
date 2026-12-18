"""Rolling-origin evaluation for the Seasonal Naive baseline."""

import argparse
from pathlib import Path

import pandas as pd

from demand_intelligence.forecasting.baseline import (
    evaluate_seasonal_naive,
)


def run_backtest(
    df: pd.DataFrame,
    origins: tuple[int, ...] = (1857, 1885, 1913),
    horizons: tuple[int, ...] = (7, 14, 28),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate independent 28-day forecast windows."""
    if not origins or not horizons or min(horizons) <= 0:
        raise ValueError("Origins and horizons must be non-empty and valid")

    max_horizon = max(horizons)
    day_columns = {
        int(col[2:]): col
        for col in df.columns
        if col.startswith("d_") and col[2:].isdigit()
    }

    all_metrics = []
    all_predictions = []

    for origin in origins:
        if origin < 7 or any(
            day not in day_columns for day in range(1, origin + max_horizon + 1)
        ):
            raise ValueError(f"Invalid forecast origin: {origin}")

        visible_columns = [
            day_columns[day] for day in range(1, origin + max_horizon + 1)
        ]

        window = df[["item_id", "store_id", *visible_columns]]

        metrics, predictions = evaluate_seasonal_naive(
            window,
            horizons=horizons,
        )

        metrics.insert(0, "origin_day", origin)
        all_metrics.append(metrics)
        all_predictions.append(predictions)

    return (
        pd.concat(all_metrics, ignore_index=True),
        pd.concat(all_predictions, ignore_index=True),
    )


def aggregate_metrics(
    predictions: pd.DataFrame,
    horizons: tuple[int, ...] = (7, 14, 28),
) -> pd.DataFrame:
    """Compute pooled MAE and WAPE over all forecast origins."""
    results = []

    for horizon in horizons:
        subset = predictions.loc[predictions["step"] <= horizon]
        error = (
            subset["actual"].astype("float64") - subset["prediction"].astype("float64")
        ).abs()
        actual_sum = subset["actual"].sum()

        results.append(
            {
                "horizon": horizon,
                "mae": float(error.mean()),
                "wape": (
                    float(error.sum() / actual_sum) if actual_sum > 0 else float("nan")
                ),
                "observations": len(subset),
            }
        )

    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/processed/ca_1_sales.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/backtesting"),
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.source)
    fold_metrics, predictions = run_backtest(df)
    summary = aggregate_metrics(predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    summary.to_csv(args.output_dir / "summary_metrics.csv", index=False)
    predictions.to_parquet(args.output_dir / "predictions.parquet", index=False)

    print("Backtesting summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
