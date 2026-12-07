
# M5 Dataset Audit Report

## 1. Purpose

This report documents the initial schema, data quality,
and referential integrity checks performed on the
M5 Forecasting Accuracy dataset.

The audit is read-only and does not modify the raw CSV files.

## 2. Dataset

Source: M5 Forecasting Accuracy (Kaggle)

Raw data directory: `data/raw/`

| File | Rows | Columns |
|---|---:|---:|
| calendar.csv | 1,969 | 14 |
| sell_prices.csv | 6,841,121 | 4 |
| sales_train_validation.csv | 30,490 | 1,919 |
| sales_train_evaluation.csv | 30,490 | 1,947 |
| sample_submission.csv | 60,980 | 29 |

Raw CSV files are excluded from Git.

## 3. Schema Inspection

The `inspect_csv_schema()` function performs bounded
sample inspection using Pandas.

It reports:
- Column names and inferred sample dtypes
- Sample missing-value counts and percentages
- Approximate sample DataFrame memory usage
- File size and sampled row count

These results describe the sampled rows, not necessarily
the entire dataset.

## 4. Calendar Integrity

Validated 1,969 calendar records.

Results:
- Duplicate day keys: 0
- Duplicate dates: 0
- Invalid dates: 0
- Missing calendar dates: 0
- Invalid day indices: 0
- Day index sequence: valid

The calendar passed the implemented integrity checks.

## 5. Sales Integrity

Validated `sales_train_evaluation.csv`.

Series key results:
- Rows: 30,490
- Unique item-store series: 30,490
- Duplicate IDs: 0
- Duplicate item-store keys: 0
- Missing key values: 0

Sales value results:
- Daily columns: 1,941
- Total sales cells: 59,181,090
- Missing or invalid cells: 0
- Negative sales cells: 0
- Zero sales cells: 40,241,819
- Zero sales percentage: 68.00%

Zero sales do not necessarily indicate zero unconstrained
customer demand. Product availability and pre-launch
periods may contribute to zero observations.

## 6. Price Integrity

Validated `sell_prices.csv`.

Key results:
- Rows: 6,841,121
- Unique store-item-week keys: 6,841,121
- Duplicate keys: 0
- Rows with missing keys: 0

Price value results:
- Missing prices: 0
- Invalid prices: 0
- Zero prices: 0
- Negative prices: 0

A temporary SQLite database was used to validate
composite key uniqueness without retaining all unique
keys in a Python set.

## 7. Referential Integrity

Sales-calendar coverage:
- Sales day columns: 1,941
- Missing calendar days: 0

Price-calendar coverage:
- Calendar weeks: 282
- Price weeks: 282
- Unmatched price weeks: 0
- Missing price week rows: 0

These checks verify key coverage. They do not prove
complete price availability for every item-store-week.

## 8. Validation and Testing

Quality checks:
- Ruff lint
- Ruff formatting
- pytest

Latest local verification: 31 tests passed.

Run the local quality checks with:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\check.ps1
```

The unit tests use synthetic CSV fixtures and do not
require downloading the Kaggle dataset.

## 9. Known Limitations

- Sample schema inspection is not full-data profiling.
- Calendar validation assumes the original M5 day-index
  convention and file ordering.
- Full sales value validation combines missing and
  non-numeric values in a single counter.
- Price key uniqueness does not imply full item-store-week
  price coverage.
- The audit does not yet check product-level price gaps
  or sales-price join coverage.
- Observed sales are not necessarily equal to
  unconstrained customer demand.

## 10. Next Steps

- Design a reproducible M5 ingestion pipeline.
- Select a deterministic product-store subset.
- Define explicit data types and memory strategies.
- Validate joins before feature engineering.
- Preserve chronological integrity to prevent data leakage.
