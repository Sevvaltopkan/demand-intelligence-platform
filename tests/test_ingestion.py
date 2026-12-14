"""Tests for M5 data ingestion utilities."""

import pandas as pd
import pytest

from demand_intelligence.data.ingestion import (
    load_processed_subset,
    load_sales_subset,
    optimize_sales_dtypes,
    save_sales_subset,
)


@pytest.fixture
def sample_sales_csv(tmp_path):
    """Create a small M5-like sales CSV."""
    path = tmp_path / "sales.csv"

    pd.DataFrame(
        {
            "id": ["A_CA_1", "B_TX_1", "C_CA_1", "D_CA_2"],
            "item_id": ["A", "B", "C", "D"],
            "store_id": ["CA_1", "TX_1", "CA_1", "CA_2"],
            "d_1": [0, 2, 3, 1],
            "d_2": [4, 1, 0, 5],
        }
    ).to_csv(path, index=False)

    return path


def test_load_sales_subset_selects_only_requested_store(sample_sales_csv):
    result = load_sales_subset(sample_sales_csv, store_id="CA_1", chunk_size=2)

    assert len(result) == 2
    assert result["store_id"].unique().tolist() == ["CA_1"]
    assert result["item_id"].tolist() == ["A", "C"]


def test_load_sales_subset_preserves_sales_values(sample_sales_csv):
    result = load_sales_subset(sample_sales_csv, chunk_size=2)

    assert result["d_1"].tolist() == [0, 3]
    assert result["d_2"].tolist() == [4, 0]


def test_load_sales_subset_is_deterministic(sample_sales_csv):
    first = load_sales_subset(sample_sales_csv, chunk_size=1)
    second = load_sales_subset(sample_sales_csv, chunk_size=3)

    pd.testing.assert_frame_equal(first, second)


def test_load_sales_subset_rejects_unknown_store(sample_sales_csv):
    with pytest.raises(ValueError, match="No sales rows found"):
        load_sales_subset(sample_sales_csv, store_id="NY_1")


def test_load_sales_subset_rejects_invalid_chunk_size(sample_sales_csv):
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        load_sales_subset(sample_sales_csv, chunk_size=0)


def test_load_sales_subset_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sales_subset(tmp_path / "missing.csv")


def test_load_sales_subset_rejects_missing_store_column(tmp_path):
    path = tmp_path / "sales.csv"

    pd.DataFrame({"item_id": ["A"], "d_1": [1]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Missing required column"):
        load_sales_subset(path)


def test_optimize_sales_dtypes_selects_smallest_unsigned_types():
    df = pd.DataFrame(
        {
            "item_id": ["A", "B", "C"],
            "d_1": pd.Series([0, 100, 255], dtype="int64"),
            "d_2": pd.Series([0, 300, 648], dtype="int64"),
            "d_3": pd.Series([0, 70000, 80000], dtype="int64"),
        }
    )

    result = optimize_sales_dtypes(df)

    assert result["d_1"].dtype == "uint8"
    assert result["d_2"].dtype == "uint16"
    assert result["d_3"].dtype == "uint32"
    assert result["item_id"].dtype == df["item_id"].dtype


def test_optimize_sales_dtypes_preserves_values_and_input():
    df = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "d_1": pd.Series([0, 648], dtype="int64"),
            "d_2": pd.Series([12, 50], dtype="int64"),
        }
    )

    original = df.copy(deep=True)

    result = optimize_sales_dtypes(df)

    for column in ["d_1", "d_2"]:
        assert result[column].tolist() == original[column].tolist()

    pd.testing.assert_frame_equal(df, original)
    assert result is not df


def test_optimize_sales_dtypes_rejects_negative_sales():
    df = pd.DataFrame({"d_1": [0, -1, 10]})

    with pytest.raises(ValueError, match="Negative sales values"):
        optimize_sales_dtypes(df)


def test_optimize_sales_dtypes_rejects_missing_sales():
    df = pd.DataFrame({"d_1": [0, None, 10]})

    with pytest.raises(ValueError, match="Missing sales values"):
        optimize_sales_dtypes(df)


def test_optimize_sales_dtypes_rejects_float_sales():
    df = pd.DataFrame({"d_1": [0.0, 1.5, 2.0]})

    with pytest.raises(ValueError, match="Non-integer sales dtype"):
        optimize_sales_dtypes(df)


def test_optimize_sales_dtypes_rejects_missing_day_columns():
    df = pd.DataFrame({"item_id": ["A"], "store_id": ["CA_1"]})

    with pytest.raises(ValueError, match="No daily sales columns"):
        optimize_sales_dtypes(df)


def test_parquet_round_trip_preserves_values_and_dtypes(tmp_path):
    """Parquet round-trip must preserve both values and dtypes."""
    df = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "store_id": ["CA_1", "CA_1"],
            "d_1": pd.Series([0, 255], dtype="uint8"),
            "d_2": pd.Series([0, 648], dtype="uint16"),
        }
    )

    output_path = tmp_path / "processed" / "sales.parquet"

    save_sales_subset(df, output_path)
    restored = load_processed_subset(output_path)

    pd.testing.assert_frame_equal(df, restored)


def test_save_sales_subset_creates_parent_directory(tmp_path):
    """Saving should create the output directory if needed."""
    df = pd.DataFrame({"d_1": [1, 2]})
    path = tmp_path / "nested" / "sales.parquet"

    save_sales_subset(df, path)

    assert path.is_file()


def test_save_sales_subset_rejects_non_parquet_path(tmp_path):
    """Output must use the expected file format."""
    df = pd.DataFrame({"d_1": [1]})

    with pytest.raises(ValueError, match="Output path"):
        save_sales_subset(df, tmp_path / "sales.csv")


def test_load_processed_subset_rejects_missing_file(tmp_path):
    """Loading a missing Parquet file should fail clearly."""
    with pytest.raises(FileNotFoundError):
        load_processed_subset(tmp_path / "missing.parquet")
