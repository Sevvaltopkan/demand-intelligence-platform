"""Tests for CSV schema inspection."""

import pandas as pd
import pytest

from demand_intelligence.data.audit import (
    inspect_csv_schema,
    validate_calendar,
    validate_price_calendar_coverage,
    validate_price_keys,
    validate_price_values,
    validate_sales_calendar_coverage,
    validate_sales_keys,
    validate_sales_values,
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


def test_validate_sales_keys_valid(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "id": ["A_CA_1", "B_CA_1"],
            "item_id": ["A", "B"],
            "dept_id": ["D1", "D1"],
            "cat_id": ["C1", "C1"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
        }
    ).to_csv(path, index=False)

    result = validate_sales_keys(path)

    assert result["is_valid"] is True
    assert result["row_count"] == 2
    assert result["unique_series_count"] == 2


def test_validate_sales_keys_duplicate_item_store(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "id": ["A_1", "A_2"],
            "item_id": ["A", "A"],
            "dept_id": ["D1", "D1"],
            "cat_id": ["C1", "C1"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
        }
    ).to_csv(path, index=False)

    result = validate_sales_keys(path)

    assert result["is_valid"] is False
    assert result["duplicate_item_store_count"] == 1


def test_validate_sales_keys_missing_key(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "id": ["A_1", "B_1"],
            "item_id": ["A", None],
            "dept_id": ["D1", "D1"],
            "cat_id": ["C1", "C1"],
            "store_id": ["CA_1", "CA_1"],
            "state_id": ["CA", "CA"],
        }
    ).to_csv(path, index=False)

    result = validate_sales_keys(path)

    assert result["is_valid"] is False
    assert result["missing_key_values"]["item_id"] == 1


def test_validate_sales_values_valid(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "d_1": [0, 3],
            "d_2": [2, 0],
        }
    ).to_csv(path, index=False)

    result = validate_sales_values(path, chunk_size=1)

    assert result["is_valid"] is True
    assert result["rows_processed"] == 2
    assert result["day_column_count"] == 2
    assert result["total_sales_cells"] == 4
    assert result["zero_sales_cells"] == 2
    assert result["zero_sales_percentage"] == 50.0


def test_validate_sales_values_negative(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "d_1": [1, -2],
            "d_2": [0, 3],
        }
    ).to_csv(path, index=False)

    result = validate_sales_values(path, chunk_size=1)

    assert result["is_valid"] is False
    assert result["negative_sales_cells"] == 1


def test_validate_sales_values_invalid_value(tmp_path):
    path = tmp_path / "sales.csv"
    pd.DataFrame(
        {
            "d_1": [1, "invalid"],
            "d_2": [0, 3],
        }
    ).to_csv(path, index=False)

    result = validate_sales_values(path, chunk_size=1)

    assert result["is_valid"] is False
    assert result["missing_or_invalid_cells"] == 1


def test_validate_price_values_valid(tmp_path):
    path = tmp_path / "prices.csv"

    pd.DataFrame({"sell_price": [1.99, 2.50, 3.75]}).to_csv(path, index=False)

    result = validate_price_values(path, chunk_size=2)

    assert result["is_valid"] is True
    assert result["rows_processed"] == 3
    assert result["missing_price_count"] == 0
    assert result["invalid_price_count"] == 0
    assert result["zero_price_count"] == 0


def test_validate_price_values_nonpositive(tmp_path):
    path = tmp_path / "prices.csv"

    pd.DataFrame({"sell_price": [1.50, 0, -2.00]}).to_csv(path, index=False)

    result = validate_price_values(path, chunk_size=2)

    assert result["is_valid"] is False
    assert result["zero_price_count"] == 1
    assert result["negative_price_count"] == 1


def test_validate_price_values_missing_and_invalid(tmp_path):
    path = tmp_path / "prices.csv"

    pd.DataFrame({"sell_price": ["2.50", None, "invalid"]}).to_csv(path, index=False)

    result = validate_price_values(path, chunk_size=2)

    assert result["is_valid"] is False
    assert result["missing_price_count"] == 1
    assert result["invalid_price_count"] == 1


def test_validate_price_values_invalid_chunk_size(tmp_path):
    path = tmp_path / "prices.csv"

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        validate_price_values(path, chunk_size=0)


def test_validate_price_keys_valid(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_1", "CA_2"],
            "item_id": ["A", "A", "A"],
            "wm_yr_wk": [11101, 11102, 11101],
        }
    ).to_csv(path, index=False)

    result = validate_price_keys(path, chunk_size=2)

    assert result["is_valid"] is True
    assert result["rows_processed"] == 3
    assert result["unique_key_count"] == 3
    assert result["duplicate_key_count"] == 0


def test_validate_price_keys_duplicate_across_chunks(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_2", "CA_1"],
            "item_id": ["A", "B", "A"],
            "wm_yr_wk": [11101, 11101, 11101],
        }
    ).to_csv(path, index=False)

    result = validate_price_keys(path, chunk_size=2)

    assert result["is_valid"] is False
    assert result["duplicate_key_count"] == 1
    assert result["unique_key_count"] == 2


def test_validate_price_keys_missing_key(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "store_id": ["CA_1", None],
            "item_id": ["A", "B"],
            "wm_yr_wk": [11101, 11102],
        }
    ).to_csv(path, index=False)

    result = validate_price_keys(path, chunk_size=1)

    assert result["is_valid"] is False
    assert result["missing_key_row_count"] == 1


def test_validate_price_keys_invalid_chunk_size(tmp_path):
    path = tmp_path / "prices.csv"

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        validate_price_keys(path, chunk_size=0)


def test_sales_calendar_coverage_valid(tmp_path):
    sales_path = tmp_path / "sales.csv"
    calendar_path = tmp_path / "calendar.csv"

    pd.DataFrame(
        {
            "id": ["A"],
            "d_1": [3],
            "d_2": [5],
        }
    ).to_csv(sales_path, index=False)

    pd.DataFrame(
        {
            "d": ["d_1", "d_2", "d_3"],
        }
    ).to_csv(calendar_path, index=False)

    result = validate_sales_calendar_coverage(sales_path, calendar_path)

    assert result["is_valid"] is True
    assert result["sales_day_count"] == 2
    assert result["missing_calendar_day_count"] == 0


def test_sales_calendar_coverage_missing_day(tmp_path):
    sales_path = tmp_path / "sales.csv"
    calendar_path = tmp_path / "calendar.csv"

    pd.DataFrame(
        {
            "id": ["A"],
            "d_1": [3],
            "d_3": [5],
        }
    ).to_csv(sales_path, index=False)

    pd.DataFrame(
        {
            "d": ["d_1", "d_2"],
        }
    ).to_csv(calendar_path, index=False)

    result = validate_sales_calendar_coverage(sales_path, calendar_path)

    assert result["is_valid"] is False
    assert result["missing_calendar_day_count"] == 1
    assert result["missing_calendar_days"] == ["d_3"]


def test_price_calendar_coverage_valid(tmp_path):
    prices_path = tmp_path / "prices.csv"
    calendar_path = tmp_path / "calendar.csv"

    pd.DataFrame(
        {
            "wm_yr_wk": [11101, 11102, 11102],
        }
    ).to_csv(prices_path, index=False)

    pd.DataFrame(
        {
            "wm_yr_wk": [11101, 11101, 11102],
        }
    ).to_csv(calendar_path, index=False)

    result = validate_price_calendar_coverage(prices_path, calendar_path, chunk_size=2)

    assert result["is_valid"] is True
    assert result["rows_processed"] == 3
    assert result["price_week_count"] == 2
    assert result["unmatched_price_week_count"] == 0


def test_price_calendar_coverage_unmatched_week(tmp_path):
    prices_path = tmp_path / "prices.csv"
    calendar_path = tmp_path / "calendar.csv"

    pd.DataFrame(
        {
            "wm_yr_wk": [11101, 11102, 11103],
        }
    ).to_csv(prices_path, index=False)

    pd.DataFrame(
        {
            "wm_yr_wk": [11101, 11102],
        }
    ).to_csv(calendar_path, index=False)

    result = validate_price_calendar_coverage(prices_path, calendar_path, chunk_size=2)

    assert result["is_valid"] is False
    assert result["unmatched_price_week_count"] == 1
    assert result["unmatched_price_weeks"] == ["11103"]


def test_price_calendar_coverage_missing_week(tmp_path):
    prices_path = tmp_path / "prices.csv"
    calendar_path = tmp_path / "calendar.csv"

    pd.DataFrame(
        {
            "wm_yr_wk": [11101, None],
        }
    ).to_csv(prices_path, index=False)

    pd.DataFrame(
        {
            "wm_yr_wk": [11101],
        }
    ).to_csv(calendar_path, index=False)

    result = validate_price_calendar_coverage(prices_path, calendar_path, chunk_size=1)

    assert result["is_valid"] is False
    assert result["missing_price_week_rows"] == 1
