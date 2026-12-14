
# M5 Subset Selection Strategy

## Purpose

Define a reproducible and leakage-aware dataset subset
for the initial demand forecasting MVP.

## Source Dataset

- Dataset: M5 Forecasting Accuracy
- Sales source: `sales_train_evaluation.csv`
- Calendar source: `calendar.csv`
- Price source: `sell_prices.csv`

## MVP Scope

The initial subset contains all product-store series
from store `CA_1`.

Selection rule:

`store_id == "CA_1"`

No sales-based ranking or future demand information
is used to select products.

## Target Variable

The forecasting target is observed daily unit sales.

Observed sales may differ from unconstrained demand
because inventory availability is not directly observed.

## Data Representation

- Initial extraction: wide format
- Forecasting pipeline: long format
- Series key: `(item_id, store_id)`
- Time key: `d`, mapped to calendar dates

## Temporal Integrity

The source evaluation file contains 1,941 daily
sales columns.

Selecting the source file does not define the
training or evaluation periods.

Train, validation, and test boundaries will be
specified separately before feature engineering
and model development.

## Reproducibility

The initial selection is deterministic because it
uses an explicit store identifier.

Source data must remain unchanged.

Processed outputs must be stored outside Git.

## Known Limitations

- One store does not represent the entire M5 dataset.
- The initial scope does not support conclusions about
  generalization across stores or states.
- Product launch dates and availability are not yet modeled.
- Price coverage for every product-store-week has not
  yet been established.
- Forecast accuracy has not yet been measured.

## Planned Validation

- Selected rows contain only store `CA_1`.
- Series keys remain unique.
- Original daily sales values are preserved.
- Input files are not modified.
- Repeated runs produce the same subset.
```


## Implemented Ingestion Pipeline

The MVP ingestion pipeline uses the following steps:

1. Load sales records for the selected store.
2. Validate and automatically downcast daily sales columns.
3. Save the optimized DataFrame in Parquet format.

Implementation:

- `src/demand_intelligence/data/ingestion.py`
- `src/demand_intelligence/data/pipeline.py`

### Run the Pipeline

From the repository root:

```powershell
python -m demand_intelligence.data.pipeline
```

Default configuration:

- Source: `data/raw/sales_train_evaluation.csv`
- Store: `CA_1`
- Output: `data/processed/ca_1_sales.parquet`
- Chunk size: 100 rows

Custom configuration:

```powershell
python -m demand_intelligence.data.pipeline `
    --source data/raw/sales_train_evaluation.csv `
    --store-id CA_1 `
    --chunk-size 100 `
    --output data/processed/ca_1_sales.parquet
```

The pipeline does not modify the original CSV files.

### Automatic Data Type Optimization

Daily sales values are validated before conversion.

The optimizer:

- Rejects missing, negative, and non-integer sales.
- Selects suitable unsigned integer types automatically.
- Preserves the original sales values.
- Does not mutate the input DataFrame.

### Measured CA_1 Results

The following measurements were obtained locally
using the M5 sales_train_evaluation.csv dataset.

| Metric | Result |
|---|---:|
| Store | CA_1 |
| Product-store series | 3,049 |
| Daily sales columns | 1,941 |
| Total columns | 1,947 |
| Original DataFrame memory | 46.19 MiB |
| Optimized DataFrame memory | 6.77 MiB |
| DataFrame memory reduction | 85.34% |
| Parquet disk size | 4.38 MiB |
| Columns converted to uint8 | 1,911 |
| Columns converted to uint16 | 30 |

The reported memory reduction is based on Pandas
DataFrame memory usage, not peak process memory.

Parquet disk size and DataFrame memory usage are
different measurements.

### Validation

The processed Parquet file was reloaded successfully.

The round-trip comparison confirmed that values,
column order, and data types were preserved.

Local quality checks:

- Ruff lint: passed
- Ruff formatting: passed
- pytest: 49 tests passed

### Current Limitations

- The pipeline processes one store per execution.
- Selected chunks are accumulated in memory.
- Source CSV row order determines output row order.
- Existing Parquet outputs can be overwritten.
- Atomic writes and dataset versioning are not implemented.
- Source file checksums and run manifests are not recorded.
- Calendar and price tables are not yet joined.
- Train/validation/test splits are not yet defined.
- The current output retains the original wide format.
```
