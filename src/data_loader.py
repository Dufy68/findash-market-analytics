"""Data loading and strict schema validation for FinDash Market Analytics."""

from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List, Tuple, Union

import pandas as pd

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "eu_stock_markets.csv"


def load_default_eu_indices(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load built-in EuStockMarkets (DAX, SMI, CAC, FTSE) daily closing prices."""
    if not path.exists():
        raise FileNotFoundError(f"Default dataset not found at {path}")
    df = pd.read_csv(path)
    return validate_and_standardize_market_df(df)


def load_uploaded_csv(
    source: Union[str, Path, bytes, BytesIO, StringIO],
    filename: str | None = None,
) -> pd.DataFrame:
    """Safely parse and validate a user-uploaded CSV file."""
    if filename is not None and not filename.lower().endswith(".csv"):
        raise ValueError("Invalid file format: only .csv files are accepted.")

    try:
        if isinstance(source, bytes):
            df = pd.read_csv(BytesIO(source))
        else:
            df = pd.read_csv(source)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc

    return validate_and_standardize_market_df(df)


def validate_and_standardize_market_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate Date column + numeric price columns, sort chronologically, drop duplicate dates."""
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    # Find Date column case-insensitively
    date_matches = [c for c in cleaned.columns if c.lower() == "date"]
    if not date_matches:
        raise ValueError("CSV must contain a 'Date' column.")
    date_col = date_matches[0]
    if date_col != "Date":
        cleaned = cleaned.rename(columns={date_col: "Date"})

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce")
    if cleaned["Date"].isna().all():
        raise ValueError("Could not parse any valid dates in the 'Date' column.")

    cleaned = cleaned.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"])

    asset_cols: List[str] = [c for c in cleaned.columns if c != "Date"]
    if not asset_cols:
        raise ValueError("CSV must contain at least one numeric index/price column.")

    valid_assets: List[str] = []
    for col in asset_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].notna().sum() >= 2:
            valid_assets.append(col)

    if not valid_assets:
        raise ValueError("No valid numeric price series with >= 2 observations found.")

    return cleaned[["Date"] + valid_assets].reset_index(drop=True)


def get_asset_columns(df: pd.DataFrame) -> List[str]:
    """Return available numeric price columns excluding Date."""
    return [c for c in df.columns if c != "Date"]


def audit_data_quality(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Produce a per-column missing/non-positive audit table and dataset metadata."""
    assets = get_asset_columns(df)
    rows = []
    for col in assets:
        s = df[col]
        rows.append(
            {
                "Index": col,
                "Observations": int(s.notna().sum()),
                "Missing": int(s.isna().sum()),
                "Non-Positive": int((s <= 0).sum()),
                "Min": round(float(s.min()), 2),
                "Median": round(float(s.median()), 2),
                "Max": round(float(s.max()), 2),
            }
        )
    meta = {
        "rows": len(df),
        "start_date": df["Date"].min().strftime("%Y-%m-%d"),
        "end_date": df["Date"].max().strftime("%Y-%m-%d"),
        "num_indices": len(assets),
    }
    return pd.DataFrame(rows), meta
