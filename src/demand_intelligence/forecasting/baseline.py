"""Seasonal naive forecasting with chronological holdout evaluation."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate_seasonal_naive(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (7, 14, 28),
    season_length: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast from the last observed seasonal cycle."""
    if not horizons or min(horizons) <= 0 or season_length <= 0:
        raise ValueError("Horizons and season length must be positive")

    days = sorted(
        (col for col in df if col.startswith("d_") and col[2:].isdigit()),
        key=lambda col: int(col[2:]),
    )
    max_horizon = max(horizons)

    if len(days) < max_horizon + season_length:
        raise ValueError("Insufficient sales history")

    if not {"item_id", "store_id"}.issubset(df.columns):
        raise ValueError("Missing series identifiers")

    indices = [int(col[2:]) for col in days]
    if any(b != a + 1 for a, b in zip(indices, indices[1:], strict=False)):
        raise ValueError("Non-consecutive days")

    sales = df[days]
    if sales.empty or sales.isna().any().any():
        raise ValueError("Sales must be complete")
    if not all(pd.api.types.is_integer_dtype(t) for t in sales.dtypes):
        raise ValueError("Sales must be integers")
    if (sales < 0).any().any():
        raise ValueError("Negative sales values")

    train = sales.iloc[:, :-max_horizon]
    actual = sales.iloc[:, -max_horizon:].to_numpy()
    last_cycle = train.iloc[:, -season_length:].to_numpy()

    prediction = np.tile(
        last_cycle,
        (1, (max_horizon + season_length - 1) // season_length),
    )[:, :max_horizon]

    results = []
    for horizon in horizons:
        y = actual[:, :horizon].astype(float)
        y_hat = prediction[:, :horizon].astype(float)
        error = np.abs(y - y_hat)
        denominator = y.sum()

        results.append(
            {
                "horizon": horizon,
                "mae": float(error.mean()),
                "wape": (
                    float(error.sum() / denominator)
                    if denominator > 0
                    else float("nan")
                ),
                "series_count": len(df),
            }
        )

    origin = indices[-max_horizon - 1]
    frames = []
    for step in range(max_horizon):
        frames.append(
            pd.DataFrame(
                {
                    "item_id": df["item_id"].to_numpy(),
                    "store_id": df["store_id"].to_numpy(),
                    "origin_day": origin,
                    "target_day": indices[-max_horizon + step],
                    "step": step + 1,
                    "actual": actual[:, step],
                    "prediction": prediction[:, step],
                }
            )
        )

    return pd.DataFrame(results), pd.concat(frames, ignore_index=True)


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
        default=Path("data/processed/baseline"),
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.source)
    metrics, predictions = evaluate_seasonal_naive(df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    predictions.to_parquet(args.output_dir / "predictions.parquet", index=False)

    print(metrics.to_string(index=False))
    print(f"Predictions: {len(predictions):,} rows")


if __name__ == "__main__":
    main()
