from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import pandas as pd

# ----------------------------------------------------
# Configuration & Paths Setup
# ----------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "retail_logs.csv"
DB_PATH = SCRIPT_DIR / "retail_warehouse.db"

# ----------------------------------------------------
# 1. Helper Functions (Data Cleaning & Normalization)
# ----------------------------------------------------
def clean_text(value: object, default: str = "Unknown") -> str:
    """ทำความสะอาดข้อความ ลบช่องว่างส่วนเกิน"""
    if pd.isna(value) or str(value).strip() == "":
        return default
    return " ".join(str(value).strip().split()).title()

def clean_number(value: object) -> float | None:
    """แปลงตัวเลข ลบสัญลักษณ์พิเศษออก"""
    if pd.isna(value) or str(value).strip() == "":
        return None
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    return float(cleaned) if cleaned else None

def parse_mixed_date(value: object) -> pd.Timestamp:
    """รองรับรูปแบบวันที่หลากหลาย"""
    text = "" if pd.isna(value) else str(value).strip()
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%Y/%m/%d"]:
        parsed = pd.to_datetime(text, format=fmt, errors="coerce")
        if not pd.isna(parsed):
            return parsed
    return pd.to_datetime(text, errors="coerce")

def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """ปรับชื่อคอลัมน์มาตรฐานเพื่อรองรับรูปแบบชื่อคอลัมน์ที่หลากหลาย"""
    mapping = {}
    for col in df.columns:
        c = col.strip().lower().replace(" ", "_")
        if c in ['transaction_id', 'order_id', 'log_id', 'id', 'receipt_id']:
            mapping[col] = 'transaction_id'
        elif c in ['location', 'store', 'store_name', 'branch', 'branch_name']:
            mapping[col] = 'store_name'
        elif c in ['product', 'product_name', 'item', 'item_name']:
            mapping[col] = 'product_name'
        elif c in ['category', 'product_category', 'item_category']:
            mapping[col] = 'category'
        elif c in ['date', 'order_date', 'timestamp', 'log_date', 'datetime', 'time']:
            mapping[col] = 'order_date'
        elif c in ['quantity', 'qty', 'amount_sold']:
            mapping[col] = 'quantity'
        elif c in ['unit_price', 'price']:
            mapping[col] = 'unit_price'
        elif c in ['total_amount', 'amount', 'total', 'sales']:
            mapping[col] = 'total_amount'
    
    return df.rename(columns=mapping)

# ----------------------------------------------------
# 2. ETL Phases
# ----------------------------------------------------
def extract() -> pd.DataFrame:
    """Phase 1: Extract ข้อมูลจาก retail_logs.csv"""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ {DATA_PATH} กรุณาตรวจสอบว่าวางไฟล์ retail_logs.csv ไว้ในโฟลเดอร์เดียวกับสคริปต์")
    
    df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")
    df = standardize_columns(df)
    
    # กรณีไม่มี transaction_id ให้สร้างอัตโนมัติ
    if "transaction_id" not in df.columns:
        df["transaction_id"] = ["TXN" + str(i+1).zfill(6) for i in range(len(df))]
        
    print(f"[Extract] Raw rows = {len(df):,}")
    return df

def transform(df: pd.DataFrame):
    """Phase 2: Transform ข้อมูลสร้าง 3 Dimensions และ 1 Fact Table"""
    # 2.1 Deduplication & Clean Columns
    df = df.drop_duplicates(subset=["transaction_id"], keep="first").copy()
    
    df["store_name"] = df.get("store_name", pd.Series(["Main Store"]*len(df))).apply(clean_text)
    df["product_name"] = df.get("product_name", pd.Series(["Unknown Product"]*len(df))).apply(clean_text)
    df["category"] = df.get("category", pd.Series(["General"]*len(df))).apply(clean_text)
    df["order_date"] = df.get("order_date", pd.Series([pd.Timestamp.now()]*len(df))).apply(parse_mixed_date)
    
    df["quantity"] = pd.to_numeric(df.get("quantity"), errors="coerce").fillna(1).astype(int)
    df["unit_price"] = df.get("unit_price", pd.Series([0]*len(df))).apply(clean_number).fillna(0.0)
    df["total_amount"] = df.get("total_amount", pd.Series([None]*len(df))).apply(clean_number)
    
    # คำนวณยอดรวมหากมีค่าว่าง
    df["total_amount"] = df["total_amount"].fillna(df["quantity"] * df["unit_price"])
    
    # กรองเฉพาะข้อมูลที่สมบูรณ์
    df = df.dropna(subset=["order_date"]).copy()
    df = df[(df["quantity"] > 0) & (df["unit_price"] >= 0)].copy()

    # --- 2.2 Create dim_location ---
    dim_location = df[["store_name"]].drop_duplicates().sort_values("store_name").reset_index(drop=True)
    dim_location.insert(0, "location_id", range(1, len(dim_location) + 1))

    # --- 2.3 Create dim_product ---
    dim_product = df[["product_name", "category"]].drop_duplicates().sort_values(["category", "product_name"]).reset_index(drop=True)
    dim_product.insert(0, "product_id", range(1, len(dim_product) + 1))

    # --- 2.4 Create dim_date ---
    dim_date = df[["order_date"]].drop_duplicates().sort_values("order_date").reset_index(drop=True).rename(columns={"order_date": "full_date"})
    dim_date["date_id"] = dim_date["full_date"].dt.strftime("%Y%m%d").astype(int)
    dim_date["day"] = dim_date["full_date"].dt.day
    dim_date["month"] = dim_date["full_date"].dt.month
    dim_date["month_name"] = dim_date["full_date"].dt.month_name()
    dim_date["quarter"] = "Q" + dim_date["full_date"].dt.quarter.astype(str)
    dim_date["year"] = dim_date["full_date"].dt.year
    dim_date = dim_date[["date_id", "full_date", "day", "month", "month_name", "quarter", "year"]]

    # --- 2.5 Map Keys Back to Fact Sales ---
    mapped = df.merge(dim_location[["location_id", "store_name"]], on="store_name", how="left")
    mapped = mapped.merge(dim_product[["product_id", "product_name", "category"]], on=["product_name", "category"], how="left")
    mapped = mapped.merge(dim_date[["date_id", "full_date"]], left_on="order_date", right_on="full_date", how="left")

    fact_sales = mapped[["transaction_id", "location_id", "product_id", "date_id", "quantity", "unit_price", "total_amount"]].copy()
    fact_sales[["location_id", "product_id", "date_id"]] = fact_sales[["location_id", "product_id", "date_id"]].astype(int)
    fact_sales["total_amount"] = fact_sales["total_amount"].round(2)

    print(f"[Transform] Locations = {len(dim_location)}, Products = {len(dim_product)}, Dates = {len(dim_date)}, Sales Facts = {len(fact_sales)}")
    return dim_location, dim_product, dim_date, fact_sales

def load(dim_location, dim_product, dim_date, fact_sales):
    """Phase 3: Load ข้อมูลลง SQLite Database (retail_warehouse.db)"""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript("""
        DROP TABLE IF EXISTS fact_sales;
        DROP TABLE IF EXISTS dim_location;
        DROP TABLE IF EXISTS dim_product;
        DROP TABLE IF EXISTS dim_date;

        CREATE TABLE dim_location (
            location_id INTEGER PRIMARY KEY,
            store_name TEXT NOT NULL UNIQUE
        );

        CREATE TABLE dim_product (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            UNIQUE(product_name, category)
        );

        CREATE TABLE dim_date (
            date_id INTEGER PRIMARY KEY,
            full_date TEXT NOT NULL UNIQUE,
            day INTEGER NOT NULL,
            month INTEGER NOT NULL,
            month_name TEXT NOT NULL,
            quarter TEXT NOT NULL,
            year INTEGER NOT NULL
        );

        CREATE TABLE fact_sales (
            transaction_id TEXT PRIMARY KEY,
            location_id INTEGER NOT NULL REFERENCES dim_location(location_id),
            product_id INTEGER NOT NULL REFERENCES dim_product(product_id),
            date_id INTEGER NOT NULL REFERENCES dim_date(date_id),
            quantity INTEGER NOT NULL CHECK(quantity > 0),
            unit_price REAL NOT NULL CHECK(unit_price >= 0),
            total_amount REAL NOT NULL CHECK(total_amount >= 0)
        );
        """)
        dim_location.to_sql("dim_location", conn, if_exists="append", index=False)
        dim_product.to_sql("dim_product", conn, if_exists="append", index=False)
        dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
        fact_sales.to_sql("fact_sales", conn, if_exists="append", index=False)
        conn.commit()
    print(f"[Load] Successfully created & loaded data to: {DB_PATH}")

def verify():
    """สอบทานและทดสอบ Query ยอดขายตามสาขา"""
    sql = """
    SELECT l.store_name, ROUND(SUM(f.total_amount), 2) AS total_sales
    FROM fact_sales f
    JOIN dim_location l ON f.location_id = l.location_id
    GROUP BY l.location_id, l.store_name
    ORDER BY total_sales DESC;
    """
    with sqlite3.connect(DB_PATH) as conn:
        result = pd.read_sql_query(sql, conn)
    print("\n[Verify] Summary Sales by Location:")
    print(result.to_string(index=False))

# ----------------------------------------------------
# Main Execution Entrypoint
# ----------------------------------------------------
if __name__ == "__main__":
    raw_df = extract()
    dim_loc, dim_prod, dim_dt, fact_s = transform(raw_df)
    load(dim_loc, dim_prod, dim_dt, fact_s)
    verify()
    print("\nETL Pipeline Executed Successfully!")