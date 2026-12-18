
## Results

| Horizon | MAE | WAPE |
|---|---:|---:|
| 7 days | 1.299 | 85.61% |
| 14 days | 1.337 | 86.49% |
| 28 days | 1.363 | 86.80% |

Evaluated 3,049 CA_1 product-store series using a
single chronological holdout with forecast origin d_1913.

The model produced 85,372 daily predictions.

Seasonal Naive provides the reference performance
for subsequent LightGBM experiments.

These results do not establish performance across
multiple forecast origins.
