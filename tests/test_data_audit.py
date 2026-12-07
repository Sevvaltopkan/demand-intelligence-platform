"""Tests for CSV schema inspection."""

import pandas as pd
import pytest

from demand_intelligence.data.audit import (
    inspect_csv_schema,
    validate_calendar,
)


def test_inspect_csv_schema(tmp_path):
    csv_path = tmp_path / "sample.csv"

    pd.DataFrame(
        {
            "item_id": ["A", "B", "C"],
            "sales": [10, 20, 30],
            "price": [1.5, None, 3.0],
        }
    ).to_csv(csv_path, index=False)

    result = inspect_csv_schema(csv_path, sample_rows=2)

    assert result["file_name"] == "sample.csv"
    assert result["sample_rows"] == 2
    assert result["column_count"] == 3
    assert result["columns"] == ["item_id", "sales", "price"]
    assert result["missing_counts"]["price"] == 1
    assert result["missing_percentages"]["price"] == 50.0
    assert result["memory_usage_mb"] >= 0


def test_inspect_csv_schema_rejects_invalid_sample_rows(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("sales\n10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sample_rows must be positive"):
        inspect_csv_schema(csv_path, sample_rows=0)


def test_inspect_csv_schema_rejects_missing_file(tmp_path):
    csv_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        inspect_csv_schema(csv_path)


def test_inspect_csv_schema_rejects_non_csv_file(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Only CSV files"):
        inspect_csv_schema(file_path)


def test_validate_calendar_valid_dates(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "d": ["d_1", "d_2", "d_3"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is True
    assert result["row_count"] == 3
    assert result["missing_date_count"] == 0


def test_validate_calendar_duplicate_day(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "d": ["d_1", "d_1", "d_3"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["duplicate_d_count"] == 1


def test_validate_calendar_invalid_date(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "invalid-date", "2024-01-03"],
            "d": ["d_1", "d_2", "d_3"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["invalid_date_count"] == 1


def test_validate_calendar_missing_date(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-03"],
            "d": ["d_1", "d_3"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["missing_date_count"] == 1
    assert result["missing_dates"] == ["2024-01-02"]


def test_validate_calendar_duplicate_date(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "d": ["d_1", "d_2"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["duplicate_date_count"] == 1


def test_validate_calendar_detects_swapped_day_indices(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "d": ["d_1", "d_3", "d_2"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["valid_day_sequence"] is False
    assert result["invalid_day_index_count"] == 0


def test_validate_calendar_detects_invalid_day_index(tmp_path):
    path = tmp_path / "calendar.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-02"],
            "d": ["d_1", "invalid"],
        }
    ).to_csv(path, index=False)

    result = validate_calendar(path)

    assert result["is_valid"] is False
    assert result["invalid_day_index_count"] == 1
    assert result["valid_day_sequence"] is False
