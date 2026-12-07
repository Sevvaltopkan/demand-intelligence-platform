"""Utilities for inspecting CSV datasets."""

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
