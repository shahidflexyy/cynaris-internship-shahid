from pathlib import Path
import pandas as pd


def create_indian_datasets(sales_csv: Path, region_csv: Path) -> None:
    """Create sample Indian e-commerce sales and city-tier CSV datasets."""
    sales = pd.DataFrame({
        "order_id": range(1001, 1013),
        "city": [
            "Bengaluru", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Pune",
            "Bengaluru", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Pune",
        ],
        "category": [
            "Electronics", "Apparel", "Electronics", "Groceries", "Electronics", "Apparel",
            "Groceries", "Electronics", "Apparel", "Electronics", "Groceries", "Electronics",
        ],
        "units": [3, 5, 2, 10, 4, 6, 8, 1, 7, 3, 12, 2],
        "revenue_inr": [45000, 12500, 32000, 6500, 58000, 15000, 5200, 18000, 17500, 41000, 7800, 29000],
    })
    regions = pd.DataFrame({
        "city": ["Bengaluru", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Pune"],
        "zone": ["South", "West", "North", "South", "South", "West"],
        "tier": ["Tier-1", "Tier-1", "Tier-1", "Tier-1", "Tier-1", "Tier-2"],
    })
    sales.to_csv(sales_csv, index=False)
    regions.to_csv(region_csv, index=False)


def run_pandas_tasks(sales_csv: Path, region_csv: Path) -> None:
    """Load Indian CSV dataset, run filter/groupby/merge/pivot_table, and compare CSV vs Parquet."""
    # Task 1: Load real Indian dataset into Pandas DataFrame and inspect shape, dtypes, head(10)
    df = pd.read_csv(sales_csv)
    regions_df = pd.read_csv(region_csv)
    print(f"=== Task 1: Shape={df.shape} ===")
    print("Dtypes:\n", df.dtypes)
    print("\nFirst 10 rows:\n", df.head(10))

    # Task 2a: Filter high-value orders above ₹15,000
    high_value = df[df["revenue_inr"] > 15000]
    print(f"\n=== Task 2a: Filtered High-Value Orders ({len(high_value)} rows) ===")
    print(high_value[["order_id", "city", "category", "revenue_inr"]])

    # Task 2b: Merge sales DataFrame with Indian city zone/tier lookup table
    merged = pd.merge(df, regions_df, on="city", how="left")

    # Task 2c: Groupby zone and category to compute total revenue and units sold
    grouped = merged.groupby(["zone", "category"], as_index=False).agg(
        total_revenue=("revenue_inr", "sum"),
        total_units=("units", "sum"),
    )
    print("\n=== Task 2b & 2c: Merged & Grouped by Zone/Category ===")
    print(grouped)

    # Task 2d: Pivot table of average revenue by city and product category
    pivot = pd.pivot_table(
        merged, values="revenue_inr", index="city", columns="category", aggfunc="mean", fill_value=0
    )
    print("\n=== Task 2d: Pivot Table (Mean Revenue INR) ===")
    print(pivot)

    # Task 3: Export cleaned merged DataFrame to CSV and Parquet and compare file sizes
    clean_csv = Path("outputs/cleaned_indian_sales.csv")
    clean_parquet = Path("outputs/cleaned_indian_sales.parquet")
    merged.to_csv(clean_csv, index=False)
    merged.to_parquet(clean_parquet, index=False)
    print("\n=== Task 3: File Size Comparison ===")
    print(f"CSV size:     {clean_csv.stat().st_size} bytes")
    print(f"Parquet size: {clean_parquet.stat().st_size} bytes")


if __name__ == "__main__":
    sales_path = Path("data/indian_sales_data.csv")
    region_path = Path("data/indian_city_zones.csv")
    create_indian_datasets(sales_path, region_path)
    run_pandas_tasks(sales_path, region_path)
