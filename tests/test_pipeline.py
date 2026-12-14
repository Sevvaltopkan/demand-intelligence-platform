"""Tests for the M5 ingestion pipeline."""

import pandas as pd

from demand_intelligence.data.pipeline import prepare_sales_subset


def test_prepare_sales_subset_round_trip(tmp_path):
    source = tmp_path / "sales.csv"
    output = tmp_path / "processed" / "ca_1_sales.parquet"

    pd.DataFrame(
        {
            "item_id": ["A", "B", "C"],
            "store_id": ["CA_1", "TX_1", "CA_1"],
            "d_1": [0, 3, 200],
            "d_2": [648, 2, 5],
        }
    ).to_csv(source, index=False)

    prepare_sales_subset(
        source=source,
        output=output,
        store_id="CA_1",
        chunk_size=1,
    )

    assert output.is_file()

    result = pd.read_parquet(output)

    assert result["item_id"].tolist() == ["A", "C"]
    assert result["store_id"].unique().tolist() == ["CA_1"]
    assert result["d_1"].tolist() == [0, 200]
    assert result["d_2"].tolist() == [648, 5]
    assert str(result["d_1"].dtype) == "uint8"
    assert str(result["d_2"].dtype) == "uint16"
