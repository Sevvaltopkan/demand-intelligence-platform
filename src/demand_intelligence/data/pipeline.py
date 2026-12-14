"""Command-line pipeline for preparing an M5 sales subset."""

import argparse
from pathlib import Path

from demand_intelligence.data.ingestion import (
    load_sales_subset,
    optimize_sales_dtypes,
    save_sales_subset,
)


def prepare_sales_subset(
    source: Path,
    output: Path,
    store_id: str = "CA_1",
    chunk_size: int = 100,
) -> None:
    """Load, optimize, and save a store-level sales subset."""
    sales = load_sales_subset(
        path=source,
        store_id=store_id,
        chunk_size=chunk_size,
    )

    optimized = optimize_sales_dtypes(sales)

    save_sales_subset(optimized, output)


def main() -> None:
    """Run the ingestion pipeline from the command line."""
    parser = argparse.ArgumentParser(description="Prepare an M5 store sales subset.")

    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/raw/sales_train_evaluation.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/ca_1_sales.parquet"),
    )
    parser.add_argument(
        "--store-id",
        default="CA_1",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100,
    )

    args = parser.parse_args()

    prepare_sales_subset(
        source=args.source,
        output=args.output,
        store_id=args.store_id,
        chunk_size=args.chunk_size,
    )

    print(f"Sales subset saved to: {args.output}")


if __name__ == "__main__":
    main()
