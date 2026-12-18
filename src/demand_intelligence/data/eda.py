"""Exploratory analysis of M5 store-level sales."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def analyze_sales(df: pd.DataFrame) -> dict:
    """Compute descriptive statistics without modifying the input."""
    day_columns = sorted(
        (c for c in df.columns if c.startswith("d_") and c[2:].isdigit()),
        key=lambda c: int(c[2:]),
    )

    required = {"item_id", "store_id", "dept_id"}
    if not required.issubset(df.columns) or not day_columns:
        raise ValueError("Missing required M5 sales columns")

    sales = df[day_columns]

    if sales.empty or sales.isna().any().any():
        raise ValueError("Sales data must be non-empty and complete")

    if not all(pd.api.types.is_integer_dtype(t) for t in sales.dtypes):
        raise ValueError("Sales values must be integers")

    if (sales < 0).any().any():
        raise ValueError("Negative sales values")

    daily_totals = sales.sum(axis=0)
    series_totals = sales.sum(axis=1)

    dept_totals = (
        pd.DataFrame(
            {
                "dept_id": df["dept_id"],
                "units": series_totals,
            }
        )
        .groupby("dept_id")["units"]
        .sum()
        .sort_values(ascending=False)
    )

    return {
        "series_count": len(df),
        "day_count": len(day_columns),
        "total_units": int(daily_totals.sum()),
        "zero_sales_pct": round(float((sales == 0).sum().sum() / sales.size * 100), 2),
        "daily_totals": daily_totals,
        "dept_totals": dept_totals,
    }


def generate_eda_report(
    source: Path,
    output_dir: Path,
) -> dict:
    """Generate EDA charts and a Markdown summary."""
    df = pd.read_parquet(source)
    results = analyze_sales(df)

    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 4))
    results["daily_totals"].plot(ax=ax)
    ax.set_title("CA_1 Daily Total Unit Sales")
    ax.set_xlabel("M5 Day Index")
    ax.set_ylabel("Units Sold")
    fig.tight_layout()
    fig.savefig(output_dir / "daily_sales.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    results["dept_totals"].plot.bar(ax=ax)
    ax.set_title("CA_1 Total Sales by Department")
    ax.set_xlabel("Department")
    ax.set_ylabel("Units Sold")
    fig.tight_layout()
    fig.savefig(output_dir / "department_sales.png", dpi=140)
    plt.close(fig)

    report = f"""# CA_1 Exploratory Data Analysis

## Summary

- Product-store series: {results["series_count"]:,}
- Historical days: {results["day_count"]:,}
- Total observed units: {results["total_units"]:,}
- Zero-sales observations: {results["zero_sales_pct"]:.2f}%

## Daily Sales

![Daily sales](daily_sales.png)

## Department Sales

![Department sales](department_sales.png)

## Limitations

- Sales are observed units, not necessarily unconstrained demand.
- Zero observations may include pre-launch or stockout periods.
- Descriptive statistics use all available historical days.
- EDA results must not be used to select training features
  based on future validation or test outcomes.
- Calendar dates and prices have not yet been joined.
"""

    (output_dir / "report.md").write_text(report, encoding="utf-8")

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/processed/ca_1_sales.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/eda"),
    )

    args = parser.parse_args()
    result = generate_eda_report(args.source, args.output_dir)

    print(f"Series: {result['series_count']:,}")
    print(f"Days: {result['day_count']:,}")
    print(f"Total units: {result['total_units']:,}")
    print(f"Zero sales: {result['zero_sales_pct']:.2f}%")
    print(f"Report: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
