
# LightGBM Forecasting Results

## Dataset
- Dataset: M5 Forecasting Accuracy
- Store: CA_1
- Product-store series: 3,049
- Target: Observed daily unit sales

## Model
- Algorithm: Global LightGBM Regressor
- Strategy: Direct multi-horizon forecasting
- Horizons: 7, 14, 28 days
- Features: Historical sales lags, rolling means,
  zero-sales rate, item/department identifiers,
  forecast step and weekly cycle

## Backtesting
- Origins: d_1857, d_1885, d_1913
- Expanding historical observations
- Model retrained for each origin
- Training targets restricted to observed history

## Results

| Horizon | Seasonal Naive WAPE | LightGBM WAPE |
|---|---:|---:|
| 7 days | 84.68% | 71.56% |
| 14 days | 85.86% | 72.41% |
| 28 days | 87.49% | 73.59% |

LightGBM outperformed Seasonal Naive across all
three evaluated forecasting horizons.

## Experiment Tracking
- MLflow with local SQLite backend
- Experiment: m5-ca1-lightgbm
- Three training/evaluation runs

## Validation
- 63 pytest tests passed
- Ruff lint and formatting checks passed
- Leakage-safe feature generation tested

## Limitations
- Evaluation covers only CA_1 and three origins.
- No hyperparameter optimization was performed.
- Price, promotions and external events are not included.
- Forecasts estimate observed sales, which may
  differ from unconstrained customer demand.
- The model is not yet production-ready.
