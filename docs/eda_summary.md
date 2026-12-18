
# M5 CA_1 Exploratory Data Analysis

## Dataset

- Store: CA_1
- Product-store series: 3,049
- Historical days: 1,941
- Observed units sold: 7,832,248
- Zero-sales observations: 63.76%

## Initial Findings

- Zero-sales observations represent a substantial
  portion of the historical sales matrix.
- The CA_1 zero-sales rate differs from the overall
  M5 evaluation dataset rate of 68.00%.
- Zero sales may include pre-launch or stockout periods.
- Additional analysis is needed to establish seasonality
  and intermittent-demand patterns.

## Outputs

The EDA pipeline generates:

- `data/processed/eda/daily_sales.png`
- `data/processed/eda/department_sales.png`
- `data/processed/eda/report.md`

Generated outputs are excluded from Git.

Run:

`python -m demand_intelligence.data.eda`

## Modeling Implications

- Start with a simple, reproducible forecasting baseline.
- Evaluate performance using chronological splits.
- Compare errors across series with different sales patterns.
- Prevent future sales observations from entering features
  or model selection.

## Limitations

This initial EDA is descriptive. It does not establish
forecast accuracy, causal effects, or unconstrained demand.
