"""Data ingestion utilities for the M5 dataset."""

from pathlib import Path

import pandas as pd


def load_sales_subset(
    path: Path,
    store_id: str = "CA_1",
    chunk_size: int = 100,
) -> pd.DataFrame:
    """Load all sales series for one store from a wide-format CSV."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not store_id:
        raise ValueError("store_id must not be empty")

    if not path.is_file():
        raise FileNotFoundError(f"Sales file not found: {path}")

    columns = pd.read_csv(path, nrows=0).columns.tolist()

    if "store_id" not in columns:
        raise ValueError("Missing required column: store_id")

    selected_chunks = []

    for chunk in pd.read_csv(path, chunksize=chunk_size):
        selected = chunk.loc[chunk["store_id"] == store_id]

        if not selected.empty:
            selected_chunks.append(selected.copy())

    if not selected_chunks:
        raise ValueError(f"No sales rows found for store: {store_id}")

    return pd.concat(selected_chunks, ignore_index=True)


def optimize_sales_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Safely downcast non-negative daily sales to unsigned integers."""
    day_columns = [
        column
        for column in df.columns
        if column.startswith("d_") and column[2:].isdigit()
    ]

    if not day_columns:
        raise ValueError("No daily sales columns found")

    # Validate all sales columns before changing any dtype.
    for column in day_columns:
        sales = df[column]

        if sales.isna().any():
            raise ValueError(f"Missing sales values: {column}")

        if not pd.api.types.is_integer_dtype(sales):
            raise ValueError(f"Non-integer sales dtype: {column}")

        if (sales < 0).any():
            raise ValueError(f"Negative sales values: {column}")

    optimized = df.copy()

    for column in day_columns:
        optimized[column] = pd.to_numeric(
            optimized[column],
            downcast="unsigned",
        )

    return optimized


def save_sales_subset(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """Save a processed sales DataFrame as Parquet."""
    if path.suffix.lower() != ".parquet":
        raise ValueError("Output path must have a .parquet extension")

    path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(
        path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )


def load_processed_subset(path: Path) -> pd.DataFrame:
    """Load a previously saved Parquet sales subset."""
    if not path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    if path.suffix.lower() != ".parquet":
        raise ValueError("Input path must have a .parquet extension")

    return pd.read_parquet(path, engine="pyarrow")
