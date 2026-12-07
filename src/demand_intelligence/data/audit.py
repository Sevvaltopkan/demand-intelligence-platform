"""Utilities for inspecting CSV datasets."""

import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import pandas as pd


def inspect_csv_schema(
    path: Path,
    sample_rows: int = 1000,
) -> dict:
    """Inspect a bounded sample of a CSV file."""
    if sample_rows <= 0:
        raise ValueError("sample_rows must be positive")

    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported")

    df = pd.read_csv(path, nrows=sample_rows)

    missing_counts = df.isna().sum()
    missing_percentages = df.isna().mean() * 100

    return {
        "file_name": path.name,
        "file_size_mb": round(path.stat().st_size / (1024**2), 2),
        "sample_rows": len(df),
        "column_count": len(df.columns),
        "columns": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "missing_counts": {
            column: int(count) for column, count in missing_counts.items()
        },
        "missing_percentages": {
            column: round(float(percentage), 2)
            for column, percentage in missing_percentages.items()
        },
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024**2),
            4,
        ),
    }


def validate_calendar(path: Path) -> dict:
    """Validate M5 calendar date integrity without modifying the source."""
    if not path.is_file():
        raise FileNotFoundError(f"Calendar file not found: {path}")

    df = pd.read_csv(path, usecols=["date", "d"], dtype={"d": "string"})

    dates = pd.to_datetime(df["date"], errors="coerce")

    duplicate_d = int(df["d"].duplicated().sum())
    duplicate_dates = int(dates.dropna().duplicated().sum())
    invalid_dates = int(dates.isna().sum())

    unique_dates = dates.dropna().drop_duplicates().sort_values()
    expected_dates = (
        pd.date_range(
            start=unique_dates.min(),
            end=unique_dates.max(),
            freq="D",
        )
        if not unique_dates.empty
        else pd.DatetimeIndex([])
    )

    missing_dates = expected_dates.difference(pd.DatetimeIndex(unique_dates))

    day_numbers = pd.to_numeric(
        df["d"].str.extract(r"^d_(\d+)$")[0],
        errors="coerce",
    )

    invalid_day_indices = int(day_numbers.isna().sum())

    expected_day_numbers = pd.Series(
        range(1, len(df) + 1),
        index=df.index,
    )

    valid_day_sequence = (
        invalid_day_indices == 0 and day_numbers.eq(expected_day_numbers).all()
    )

    is_valid = (
        duplicate_d == 0
        and duplicate_dates == 0
        and invalid_dates == 0
        and len(missing_dates) == 0
        and valid_day_sequence
    )

    return {
        "file_name": path.name,
        "row_count": len(df),
        "duplicate_d_count": duplicate_d,
        "duplicate_date_count": duplicate_dates,
        "invalid_date_count": invalid_dates,
        "missing_date_count": len(missing_dates),
        "missing_dates": [date.strftime("%Y-%m-%d") for date in missing_dates],
        "is_valid": bool(is_valid),
        "invalid_day_index_count": invalid_day_indices,
        "valid_day_sequence": bool(valid_day_sequence),
    }


def validate_sales_keys(path: Path) -> dict:
    """Validate product-store series keys in an M5 sales CSV."""
    if not path.is_file():
        raise FileNotFoundError(f"Sales file not found: {path}")

    key_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]

    df = pd.read_csv(path, usecols=key_columns)

    missing_counts = df.isna().sum()

    duplicate_ids = int(df["id"].duplicated().sum())
    duplicate_item_store = int(df.duplicated(subset=["item_id", "store_id"]).sum())

    missing_key_values = {
        column: int(missing_counts[column])
        for column in key_columns
        if missing_counts[column] > 0
    }

    is_valid = (
        duplicate_ids == 0 and duplicate_item_store == 0 and not missing_key_values
    )

    return {
        "file_name": path.name,
        "row_count": len(df),
        "unique_series_count": int(
            df[["item_id", "store_id"]].drop_duplicates().shape[0]
        ),
        "duplicate_id_count": duplicate_ids,
        "duplicate_item_store_count": duplicate_item_store,
        "missing_key_values": missing_key_values,
        "is_valid": bool(is_valid),
    }


def validate_sales_values(
    path: Path,
    chunk_size: int = 100,
) -> dict:
    """Validate daily sales values using bounded CSV chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not path.is_file():
        raise FileNotFoundError(f"Sales file not found: {path}")

    day_columns = [
        column
        for column in pd.read_csv(path, nrows=0).columns
        if column.startswith("d_") and column[2:].isdigit()
    ]

    if not day_columns:
        raise ValueError("No daily sales columns found")

    total_cells = 0
    missing_cells = 0
    negative_cells = 0
    zero_cells = 0
    rows_processed = 0

    for chunk in pd.read_csv(
        path,
        usecols=day_columns,
        chunksize=chunk_size,
        dtype="string",
    ):
        numeric = chunk.apply(pd.to_numeric, errors="coerce")

        total_cells += int(numeric.size)
        missing_cells += int(numeric.isna().sum().sum())
        negative_cells += int((numeric < 0).sum().sum())
        zero_cells += int((numeric == 0).sum().sum())
        rows_processed += len(chunk)

    is_valid = missing_cells == 0 and negative_cells == 0

    return {
        "file_name": path.name,
        "rows_processed": rows_processed,
        "day_column_count": len(day_columns),
        "total_sales_cells": total_cells,
        "missing_or_invalid_cells": missing_cells,
        "negative_sales_cells": negative_cells,
        "zero_sales_cells": zero_cells,
        "zero_sales_percentage": round(zero_cells / total_cells * 100, 2)
        if total_cells
        else 0.0,
        "is_valid": bool(is_valid),
    }


def validate_price_values(
    path: Path,
    chunk_size: int = 100_000,
) -> dict:
    """Validate M5 selling prices using bounded CSV chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not path.is_file():
        raise FileNotFoundError(f"Price file not found: {path}")

    rows_processed = 0
    missing_prices = 0
    invalid_prices = 0
    zero_prices = 0
    negative_prices = 0

    for chunk in pd.read_csv(
        path,
        usecols=["sell_price"],
        chunksize=chunk_size,
        dtype={"sell_price": "string"},
    ):
        raw_prices = chunk["sell_price"]
        prices = pd.to_numeric(raw_prices, errors="coerce")

        missing = raw_prices.isna()
        invalid = raw_prices.notna() & prices.isna()

        rows_processed += len(chunk)
        missing_prices += int(missing.sum())
        invalid_prices += int(invalid.sum())
        zero_prices += int((prices == 0).sum())
        negative_prices += int((prices < 0).sum())

    is_valid = (
        missing_prices == 0
        and invalid_prices == 0
        and zero_prices == 0
        and negative_prices == 0
    )

    return {
        "file_name": path.name,
        "rows_processed": rows_processed,
        "missing_price_count": missing_prices,
        "invalid_price_count": invalid_prices,
        "zero_price_count": zero_prices,
        "negative_price_count": negative_prices,
        "is_valid": bool(is_valid),
    }


def validate_price_keys(
    path: Path,
    chunk_size: int = 100_000,
) -> dict:
    """Validate M5 price keys using a temporary SQLite database."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not path.is_file():
        raise FileNotFoundError(f"Price file not found: {path}")

    key_columns = ["store_id", "item_id", "wm_yr_wk"]

    duplicate_keys = 0
    missing_key_rows = 0
    rows_processed = 0

    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "price_keys.db"

        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute(
                """
                CREATE TABLE price_keys (
                    store_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    wm_yr_wk TEXT NOT NULL,
                    PRIMARY KEY (store_id, item_id, wm_yr_wk)
                )
                """
            )

            for chunk in pd.read_csv(
                path,
                usecols=key_columns,
                chunksize=chunk_size,
                dtype={column: "string" for column in key_columns},
            ):
                rows_processed += len(chunk)

                missing_key_rows += int(chunk[key_columns].isna().any(axis=1).sum())

                valid_keys = chunk.dropna(subset=key_columns)

                before = connection.total_changes

                connection.executemany(
                    """
                    INSERT OR IGNORE INTO price_keys
                    (store_id, item_id, wm_yr_wk)
                    VALUES (?, ?, ?)
                    """,
                    valid_keys[key_columns].itertuples(index=False, name=None),
                )

                inserted = connection.total_changes - before
                duplicate_keys += len(valid_keys) - inserted

            unique_key_count = connection.execute(
                "SELECT COUNT(*) FROM price_keys"
            ).fetchone()[0]

    is_valid = duplicate_keys == 0 and missing_key_rows == 0

    return {
        "file_name": path.name,
        "rows_processed": rows_processed,
        "unique_key_count": unique_key_count,
        "duplicate_key_count": duplicate_keys,
        "missing_key_row_count": missing_key_rows,
        "is_valid": bool(is_valid),
    }


def validate_sales_calendar_coverage(
    sales_path: Path,
    calendar_path: Path,
) -> dict:
    """Check whether every sales day column exists in the calendar."""
    for path in (sales_path, calendar_path):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    sales_columns = pd.read_csv(sales_path, nrows=0).columns

    day_columns = [
        column
        for column in sales_columns
        if column.startswith("d_") and column[2:].isdigit()
    ]

    if not day_columns:
        raise ValueError("No daily sales columns found")

    calendar = pd.read_csv(
        calendar_path,
        usecols=["d"],
        dtype={"d": "string"},
    )

    calendar_days = set(calendar["d"].dropna())
    missing_days = sorted(
        set(day_columns) - calendar_days,
        key=lambda day: int(day[2:]),
    )

    return {
        "sales_day_count": len(day_columns),
        "missing_calendar_day_count": len(missing_days),
        "missing_calendar_days": missing_days,
        "is_valid": len(missing_days) == 0,
    }


def validate_price_calendar_coverage(
    prices_path: Path,
    calendar_path: Path,
    chunk_size: int = 100_000,
) -> dict:
    """Check whether price weeks exist in the M5 calendar."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    for path in (prices_path, calendar_path):
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {path}")

    calendar = pd.read_csv(
        calendar_path,
        usecols=["wm_yr_wk"],
        dtype={"wm_yr_wk": "string"},
    )

    calendar_weeks = set(calendar["wm_yr_wk"].dropna())
    price_weeks = set()
    rows_processed = 0
    missing_week_rows = 0

    for chunk in pd.read_csv(
        prices_path,
        usecols=["wm_yr_wk"],
        dtype={"wm_yr_wk": "string"},
        chunksize=chunk_size,
    ):
        rows_processed += len(chunk)
        missing_week_rows += int(chunk["wm_yr_wk"].isna().sum())
        price_weeks.update(chunk["wm_yr_wk"].dropna().unique())

    unmatched_weeks = sorted(price_weeks - calendar_weeks)

    is_valid = missing_week_rows == 0 and len(unmatched_weeks) == 0

    return {
        "rows_processed": rows_processed,
        "calendar_week_count": len(calendar_weeks),
        "price_week_count": len(price_weeks),
        "missing_price_week_rows": missing_week_rows,
        "unmatched_price_week_count": len(unmatched_weeks),
        "unmatched_price_weeks": unmatched_weeks,
        "is_valid": bool(is_valid),
    }
