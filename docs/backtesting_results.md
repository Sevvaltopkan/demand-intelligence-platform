
# Rolling-Origin Backtesting

## Configuration

- Dataset: M5 CA_1
- Series: 3,049
- Forecast origins: d_1857, d_1885, d_1913
- Horizons: 7, 14, 28 days
- Baseline: Seasonal Naive (7-day seasonality)

## Results

| Horizon | MAE | WAPE |
|---|---:|---:|
| 7 days | 1.278 | 84.68% |
| 14 days | 1.306 | 85.86% |
| 28 days | 1.323 | 87.49% |

Metrics are pooled across the three forecast origins.

## Data Integrity

- Forecasts use only observations available at each origin.
- Holdout observations are excluded from forecast generation.
- Metric calculations convert unsigned sales values to float64
  before subtraction to prevent integer overflow.

## Limitations

- Three non-overlapping evaluation windows.
- Only the CA_1 store is evaluated.
- The baseline does not use prices, events or calendar features.
- LightGBM will be evaluated using the same forecast origins.
