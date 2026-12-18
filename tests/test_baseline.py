"""Tests for the seasonal naive baseline."""

import pandas as pd
import pytest

from demand_intelligence.forecasting.baseline import (
    evaluate_seasonal_naive,
)


def make_sales(values):
    return pd.DataFrame(
        {
            "item_id": ["A"],
            "store_id": ["CA_1"],
            **{f"d_{i + 1}": [v] for i, v in enumerate(values)},
        }
    )


def test_seasonal_naive_repeats_last_week():
    values = [1, 2, 3, 4, 5, 6, 7] * 6
    metrics, predictions = evaluate_seasonal_naive(make_sales(values))

    assert metrics["horizon"].tolist() == [7, 14, 28]
    assert metrics["mae"].tolist() == [0.0, 0.0, 0.0]
    assert predictions["prediction"].tolist() == values[-28:]


def test_holdout_does_not_leak():
    values = [1, 2, 3, 4, 5, 6, 7] * 6
    altered = values[:14] + [100] * 28

    _, first = evaluate_seasonal_naive(make_sales(values))
    _, second = evaluate_seasonal_naive(make_sales(altered))

    assert first["prediction"].tolist() == second["prediction"].tolist()
    assert first["actual"].tolist() != second["actual"].tolist()


def test_zero_sales_wape():
    metrics, _ = evaluate_seasonal_naive(make_sales([0] * 42))

    assert metrics["mae"].eq(0).all()
    assert metrics["wape"].isna().all()


def test_insufficient_history():
    with pytest.raises(ValueError, match="Insufficient"):
        evaluate_seasonal_naive(make_sales([1] * 20))
