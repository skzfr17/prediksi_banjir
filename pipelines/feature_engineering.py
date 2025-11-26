import pandas as pd
import numpy as np

FEATURES_BASE = ["Tn","Tx","Tavg","RH_avg","RR","ss","ff_x","ddd_x","ff_avg"]
TARGET = "flood"

def _encode_wind_direction(df: pd.DataFrame, col: str = "ddd_x") -> pd.DataFrame:
    mapping = {"N":0,"NNE":22.5,"NE":45,"ENE":67.5,"E":90,"ESE":112.5,"SE":135,"SSE":157.5,
               "S":180,"SSW":202.5,"SW":225,"WSW":247.5,"W":270,"WNW":292.5,"NW":315,"NNW":337.5}
    s = df[col].astype(str).str.strip()
    deg = pd.to_numeric(s, errors="coerce")
    deg = deg.fillna(s.map(mapping))
    radians = np.deg2rad(deg.astype(float))
    df["ddd_x_sin"] = np.sin(radians)
    df["ddd_x_cos"] = np.cos(radians)
    df[["ddd_x_sin","ddd_x_cos"]] = df[["ddd_x_sin","ddd_x_cos"]].fillna(0)
    return df

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # hitung lag RR
    df = df.sort_values("date")
    for i in range(1,4):
        df[f"RR_lag{i}"] = df["RR"].shift(i).fillna(0)

    # encode wind
    df = _encode_wind_direction(df, "ddd_x")

    # rolling RR 3 hari
    df["RR_rolling3"] = df["RR"].rolling(window=3, min_periods=1).mean()

    final_features = FEATURES_BASE + ["RR_lag1","RR_lag2","RR_lag3","ddd_x_sin","ddd_x_cos","RR_rolling3"]
    for col in final_features:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    return df[["date"] + final_features + [TARGET]]