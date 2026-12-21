"""Tests for leakage-safe LightGBM forecasting."""

import numpy as np
import pandas as pd
import pytest

from demand_intelligence.forecasting.lightgbm_model import (
    build_features,
    run_lightgbm_backtest,
)


def test_features_do_not_use_future_sales():
    sales = np.arange(140, dtype=np.float32).reshape(2, 70)
    changed = sales.copy()
    changed[:, 35:] = 9999

    original = build_features(sales, 35, np.array([0, 1]), np.array([0, 0]))
    modified = build_features(changed, 35, np.array([0, 1]), np.array([0, 0]))

    pd.testing.assert_frame_equal(original, modified)


def test_feature_shape():
    sales = np.ones((2, 70), dtype=np.float32)
    features = build_features(sales, 35, np.array([0, 1]), np.array([0, 0]))

    assert features.shape == (56, 11)
    assert features["step"].max() == 28


def test_lightgbm_small_backtest(tmp_path):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("test-lightgbm")

    df = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "store_id": ["CA_1", "CA_1"],
            "dept_id": ["D1", "D1"],
            **{f"d_{day}": [day % 7, (day + 2) % 7] for day in range(1, 71)},
        }
    )

    metrics, predictions = run_lightgbm_backtest(
        df,
        origins=(56,),
        training_windows=1,
        horizon=7,
        estimators=5,
    )

    assert len(metrics) == 1
    assert len(predictions) == 14
    assert predictions["target_day"].min() == 57
    assert predictions["target_day"].max() == 63
    assert (predictions["prediction"] >= 0).all()


def test_invalid_origin():
    sales = np.ones((1, 30), dtype=np.float32)

    with pytest.raises(ValueError, match="Invalid"):
        build_features(sales, 20, np.array([0]), np.array([0]))
