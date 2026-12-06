"""
Data Cleaning & Visualization Project
Run: python main.py
Input: raw_sales_data.csv
Output: outputs/cleaned_sales_data.csv and PNG charts
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "raw_sales_data.csv")
print("Original rows:", len(df))
print("\nMissing values before cleaning:\n", df.isna().sum())
print("Duplicate rows before cleaning:", df.duplicated().sum())

# 1. Remove exact duplicate rows
df = df.drop_duplicates().copy()

# 2. Convert columns to appropriate data types
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
for col in ["units_sold", "unit_price_inr", "sales_inr"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Treat invalid units as missing
df.loc[df["units_sold"] <= 0, "units_sold"] = pd.NA

# 4. Fill missing values
df["region"] = df["region"].fillna("Unknown")
df["units_sold"] = df["units_sold"].fillna(df["units_sold"].median()).round().astype(int)
df["unit_price_inr"] = df.groupby("product")["unit_price_inr"].transform(
    lambda values: values.fillna(values.median())
)
df["unit_price_inr"] = df["unit_price_inr"].fillna(df["unit_price_inr"].median())

# 5. Recalculate sales so values agree with units and unit price
df["sales_inr"] = df["units_sold"] * df["unit_price_inr"]

# 6. Detect and cap high outliers using the IQR upper fence
q1 = df["sales_inr"].quantile(0.25)
q3 = df["sales_inr"].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
outlier_count = int((df["sales_inr"] > upper_fence).sum())
df["sales_inr"] = df["sales_inr"].clip(upper=upper_fence)

# 7. Save cleaned data
df.to_csv(OUT / "cleaned_sales_data.csv", index=False)

# 8. Create visualizations
charts = [
    ("product", "Total Sales by Product", "sales_by_product.png"),
    ("region", "Total Sales by Region", "sales_by_region.png"),
]
for group_col, title, filename in charts:
    values = df.groupby(group_col)["sales_inr"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    values.plot(kind="bar")
    plt.title(title)
    plt.xlabel(group_col.replace("_", " ").title())
    plt.ylabel("Sales (INR)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=160)
    plt.close()

weekly = df.groupby(df["order_date"].dt.to_period("W"))["sales_inr"].sum()
weekly.index = weekly.index.astype(str)
plt.figure(figsize=(9, 5))
weekly.plot(marker="o")
plt.title("Weekly Sales Trend")
plt.xlabel("Week")
plt.ylabel("Sales (INR)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(OUT / "weekly_sales_trend.png", dpi=160)
plt.close()

print("\nCleaning complete.")
print("Rows after duplicate removal:", len(df))
print("High outliers capped:", outlier_count)
print("Missing values after cleaning:\n", df.isna().sum())
print("Files saved in:", OUT)
