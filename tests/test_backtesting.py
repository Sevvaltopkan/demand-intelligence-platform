"""Tests for rolling-origin backtesting."""

import pandas as pd
import pytest

from demand_intelligence.forecasting.backtesting import (
    aggregate_metrics,
    run_backtest,
)


def make_sales(values):
    return pd.DataFrame(
        {
            "item_id": ["A"],
            "store_id": ["CA_1"],
            **{f"d_{i + 1}": [value] for i, value in enumerate(values)},
        }
    )


def test_repeating_week_has_zero_error():
    df = make_sales([1, 2, 3, 4, 5, 6, 7] * 14)

    metrics, predictions = run_backtest(df, origins=(42, 70))
    summary = aggregate_metrics(predictions)

    assert len(metrics) == 6
    assert len(predictions) == 56
    assert metrics["mae"].eq(0).all()
    assert summary["wape"].eq(0).all()


def test_future_values_do_not_change_forecast():
    values = [1, 2, 3, 4, 5, 6, 7] * 10
    altered = values[:42] + [100] * 28

    _, first = run_backtest(make_sales(values), origins=(42,))
    _, second = run_backtest(make_sales(altered), origins=(42,))

    assert first["prediction"].tolist() == (second["prediction"].tolist())
    assert first["actual"].tolist() != (second["actual"].tolist())


def test_invalid_origin_is_rejected():
    with pytest.raises(ValueError, match="Invalid"):
        run_backtest(
            make_sales([1] * 42),
            origins=(42,),
        )


def test_aggregate_metrics_handles_unsigned_values():
    predictions = pd.DataFrame(
        {
            "step": [1, 2],
            "actual": pd.Series([0, 10], dtype="uint8"),
            "prediction": pd.Series([5, 5], dtype="uint8"),
        }
    )

    summary = aggregate_metrics(predictions, horizons=(2,))

    assert summary.loc[0, "mae"] == 5.0
    assert summary.loc[0, "wape"] == 1.0
