"""Tests for M5 exploratory data analysis."""

import pandas as pd

from demand_intelligence.data.eda import (
    analyze_sales,
    generate_eda_report,
)


def test_analyze_sales_metrics():
    df = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "store_id": ["CA_1", "CA_1"],
            "dept_id": ["D1", "D2"],
            "d_1": [0, 2],
            "d_2": [3, 0],
        }
    )

    result = analyze_sales(df)

    assert result["series_count"] == 2
    assert result["day_count"] == 2
    assert result["total_units"] == 5
    assert result["zero_sales_pct"] == 50.0
    assert result["daily_totals"].tolist() == [2, 3]
    assert result["dept_totals"].to_dict() == {"D1": 3, "D2": 2}


def test_generate_eda_report(tmp_path):
    source = tmp_path / "sales.parquet"
    output = tmp_path / "eda"

    pd.DataFrame(
        {
            "item_id": ["A"],
            "store_id": ["CA_1"],
            "dept_id": ["D1"],
            "d_1": [0],
            "d_2": [4],
        }
    ).to_parquet(source, index=False)

    generate_eda_report(source, output)

    assert (output / "daily_sales.png").is_file()
    assert (output / "department_sales.png").is_file()
    assert (output / "report.md").is_file()
    assert "50.00%" in (output / "report.md").read_text(encoding="utf-8")
