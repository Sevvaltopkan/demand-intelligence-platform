"""Leakage-safe direct multi-horizon LightGBM forecasting."""

import argparse
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd

from demand_intelligence.forecasting.backtesting import (
    aggregate_metrics,
    run_backtest,
)

ORIGINS = (1857, 1885, 1913)
HORIZON = 28


def build_features(
    sales: np.ndarray,
    origin: int,
    item_codes: np.ndarray,
    dept_codes: np.ndarray,
    horizon: int = HORIZON,
) -> pd.DataFrame:
    """Use sales observed no later than the forecast origin."""
    if origin < 28 or origin > sales.shape[1] or horizon < 1:
        raise ValueError("Invalid forecast origin or horizon")

    history = sales[:, :origin].astype(np.float32)
    recent = history[:, -28:]
    n = len(sales)

    features = {
        "item_code": np.repeat(item_codes, horizon),
        "dept_code": np.repeat(dept_codes, horizon),
        "lag_1": np.repeat(history[:, -1], horizon),
        "lag_7": np.repeat(history[:, -7], horizon),
        "lag_14": np.repeat(history[:, -14], horizon),
        "lag_28": np.repeat(history[:, -28], horizon),
        "mean_7": np.repeat(history[:, -7:].mean(axis=1), horizon),
        "mean_28": np.repeat(recent.mean(axis=1), horizon),
        "zero_rate_28": np.repeat((recent == 0).mean(axis=1), horizon),
        "step": np.tile(np.arange(1, horizon + 1), n),
        "week_cycle": np.tile((origin + np.arange(1, horizon + 1)) % 7, n),
    }
    return pd.DataFrame(features)


def run_lightgbm_backtest(
    df: pd.DataFrame,
    origins: tuple[int, ...] = ORIGINS,
    training_windows: int = 8,
    horizon: int = HORIZON,
    estimators: int = 120,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retrain at every origin using only previously observed targets."""
    if training_windows < 1 or estimators < 1 or horizon < 1:
        raise ValueError("Invalid training configuration")

    days = sorted(
        (c for c in df if c.startswith("d_") and c[2:].isdigit()),
        key=lambda c: int(c[2:]),
    )
    if not days or [int(c[2:]) for c in days] != list(range(1, len(days) + 1)):
        raise ValueError("Expected consecutive days starting at d_1")
    if not {"item_id", "store_id", "dept_id"}.issubset(df.columns):
        raise ValueError("Missing M5 identifiers")
    if df.empty or df[days].isna().any().any():
        raise ValueError("Missing sales observations")

    sales = df[days].to_numpy(dtype=np.float32)
    if not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Sales must be finite and non-negative")

    item_codes = pd.Categorical(df["item_id"]).codes
    dept_codes = pd.Categorical(df["dept_id"]).codes

    all_predictions = []
    fold_metrics = []

    for origin in origins:
        if origin < 28 + horizon or origin + horizon > len(days):
            raise ValueError(f"Invalid evaluation origin: {origin}")

        # Every training target is at or before this fold's origin.
        train_origins = [
            origin - horizon * k
            for k in range(training_windows, 0, -1)
            if origin - horizon * k >= 28
        ]
        if not train_origins:
            raise ValueError("No valid training origins")

        x_train = pd.concat(
            [
                build_features(sales, t, item_codes, dept_codes, horizon)
                for t in train_origins
            ],
            ignore_index=True,
        )
        y_train = np.concatenate(
            [sales[:, t : t + horizon].reshape(-1) for t in train_origins]
        )

        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=estimators,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )

        model.fit(
            x_train,
            y_train,
            categorical_feature=["item_code", "dept_code"],
        )

        x_test = build_features(sales, origin, item_codes, dept_codes, horizon)
        forecast = np.maximum(model.predict(x_test), 0.0)
        actual = sales[:, origin : origin + horizon].reshape(-1)

        n = len(df)
        predictions = pd.DataFrame(
            {
                "item_id": np.repeat(df["item_id"].to_numpy(), horizon),
                "store_id": np.repeat(df["store_id"].to_numpy(), horizon),
                "origin_day": origin,
                "target_day": np.tile(np.arange(origin + 1, origin + horizon + 1), n),
                "step": np.tile(np.arange(1, horizon + 1), n),
                "actual": actual,
                "prediction": forecast,
            }
        )
        all_predictions.append(predictions)

        metrics = aggregate_metrics(predictions, horizons=(horizon,))
        metrics.insert(0, "origin_day", origin)
        fold_metrics.append(metrics)

        with mlflow.start_run(run_name=f"lightgbm-origin-{origin}"):
            mlflow.log_params(
                {
                    "origin": origin,
                    "horizon": horizon,
                    "training_windows": len(train_origins),
                    "n_estimators": estimators,
                    "learning_rate": 0.05,
                    "num_leaves": 31,
                }
            )
            mlflow.log_metrics(
                {
                    "mae": float(metrics.loc[0, "mae"]),
                    "wape": float(metrics.loc[0, "wape"]),
                }
            )

    return (
        pd.concat(fold_metrics, ignore_index=True),
        pd.concat(all_predictions, ignore_index=True),
    )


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
        default=Path("data/processed/lightgbm"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tracking_db = Path("data/processed/mlflow.db")
    tracking_db.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{tracking_db.resolve().as_posix()}")
    mlflow.set_experiment("m5-ca1-lightgbm")

    df = pd.read_parquet(args.source)

    fold_metrics, predictions = run_lightgbm_backtest(df)
    lightgbm_summary = aggregate_metrics(predictions)

    _, baseline_predictions = run_backtest(df)
    baseline_summary = aggregate_metrics(baseline_predictions)

    comparison = pd.concat(
        [
            baseline_summary.assign(model="seasonal_naive"),
            lightgbm_summary.assign(model="lightgbm"),
        ],
        ignore_index=True,
    )

    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)
    comparison.to_csv(args.output_dir / "comparison.csv", index=False)
    predictions.to_parquet(args.output_dir / "predictions.parquet", index=False)

    print(comparison.to_string(index=False))
    print(f"MLflow tracking: {tracking_db}")


if __name__ == "__main__":
    main()
