from pathlib import Path
import numpy as np
import pandas as pd


def create_messy_dataset(raw_csv: Path) -> None:
    """Write a realistic messy Indian applicant CSV with nulls, duplicates, bad types, and outliers."""
    raw_text = """applicant_id,email,city,cgpa,stipend_inr,applied_date
101, ASHA@X.IN , Bengaluru ,8.9,25000,2026-01-05
102,ravi@x.in,pune,7.4,18000,2026-01-07
101,asha@x.in,BENGALURU,8.9,25000,2026-01-05
103,neha@x.in,Pune,,22000,2026-01-09
104,arjun@x.in,JAIPUR,invalid,20000,2026-02-11
105,sara@x.in,Mumbai,9.1,,not_a_date
106,kiran@x.in,Delhi,8.2,24000,2026-02-15
107,dev@x.in,Hyderabad,8.5,250000,2026-02-18
"""
    raw_csv.write_text(raw_text.strip() + "\n", encoding="utf-8")


def clean_and_inspect(raw_csv: Path, clean_csv: Path) -> pd.DataFrame:
    """Inspect raw CSV, standardize text/types, deduplicate, impute nulls, and flag IQR outliers."""
    df = pd.read_csv(raw_csv)
    print(f"=== Raw Inspection: shape={df.shape} ===")
    print("Missing values before cleaning:\n", df.isna().sum())

    # 1. Standardize strings before deduplication so ' Bengaluru ' and 'BENGALURU' match
    df["email"] = df["email"].str.strip().str.lower()
    df["city"] = df["city"].str.strip().str.title()

    # 2. Remove duplicate records
    dup_count = int(df.duplicated(subset=["applicant_id", "email"]).sum())
    df = df.drop_duplicates(subset=["applicant_id", "email"], keep="first").copy()

    # 3. Coerce numeric and datetime columns safely
    df["cgpa"] = pd.to_numeric(df["cgpa"], errors="coerce")
    df["stipend_inr"] = pd.to_numeric(df["stipend_inr"], errors="coerce")
    df["applied_date"] = pd.to_datetime(df["applied_date"], errors="coerce")

    # 4. Impute missing numerical values with median (outlier-resistant)
    df["cgpa"] = df["cgpa"].fillna(df["cgpa"].median())
    df["stipend_inr"] = df["stipend_inr"].fillna(df["stipend_inr"].median())

    # 5. Detect outliers on stipend_inr using the IQR rule
    q1, q3 = df["stipend_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["is_stipend_outlier"] = ~df["stipend_inr"].between(lower, upper)

    df.to_csv(clean_csv, index=False)
    print(f"\n=== Cleaned Summary: shape={df.shape}, duplicates_removed={dup_count} ===")
    print("Missing values after cleaning:\n", df.isna().sum())
    print("\nCleaned DataFrame:\n", df)
    return df


if __name__ == "__main__":
    raw_path = Path("data/messy_applicant_records.csv")
    clean_path = Path("outputs/cleaned_applicant_records.csv")
    create_messy_dataset(raw_path)
    clean_and_inspect(raw_path, clean_path)
