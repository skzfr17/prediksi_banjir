import pandas as pd
import numpy as np
import re

def _to_numeric_clean(series: pd.Series) -> pd.Series:
    s = series.astype(str).fillna("")
    s = s.str.replace(r"[^0-9\.\-]", "", regex=True)

    def fix_many_dots(x):
        if not x: return x
        parts = x.split('.')
        if len(parts) > 1 and all(p.isdigit() for p in parts):
            return "".join(parts)
        return x

    s = s.apply(fix_many_dots)
    return pd.to_numeric(s, errors="coerce")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("[CLEANING] Starting cleaning...")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")

    numeric_cols = [
        "Tn", "Tx", "Tavg", "RH_avg", "RR", "ss",
        "ff_x", "ddd_x", "ff_avg",
        "RR_lag1", "RR_lag2", "RR_lag3"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = _to_numeric_clean(df[col])

    if "flood" in df.columns:
        df["flood"] = pd.to_numeric(df["flood"], errors="coerce").fillna(0).astype(int)
    else:
        raise KeyError("Missing required column 'flood'")

    df = df.drop_duplicates()
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    df = df.dropna(subset=["date"])
    print("[CLEANING] Done. Shape:", df.shape)
    return df