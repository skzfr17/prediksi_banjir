import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime, timedelta

# ==== Path model ====
MODEL_PATH = "C:/Users/bayyi/OneDrive/Documents/AI COMPUTING/projek_banjir/include/model/model.pkl"

# ==== Load model + scaler + features ====
with open(MODEL_PATH, "rb") as f:
    saved = pickle.load(f)
model = saved["model"]
scaler = saved["scaler"]
features = saved["features"]

st.title("Flood Prediction Inference")
st.write("Upload CSV berisi data harian, sistem akan otomatis menghitung lag dan prediksi banjir.")

# ==== Upload CSV ====
uploaded_file = st.file_uploader("Pilih file CSV", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    
    # Pastikan kolom minimum ada
    required_cols = ["date", "Tn","Tx","Tavg","RH_avg","RR","ss","ff_x","ddd_x","ff_avg"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"Kolom hilang di CSV: {missing}")
    else:
        # Pastikan date datetime
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        
        # Hitung RR_lag1,2,3
        df = df.sort_values("date")
        df["RR_lag1"] = df["RR"].shift(1).fillna(0)
        df["RR_lag2"] = df["RR"].shift(2).fillna(0)
        df["RR_lag3"] = df["RR"].shift(3).fillna(0)
        
        # Encode wind direction ddd_x -> sin/cos
        def encode_wind(df):
            mapping = {
                "N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5,
                "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
                "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5,
                "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5
            }
            deg = pd.to_numeric(df["ddd_x"], errors="coerce")
            deg = deg.fillna(df["ddd_x"].map(mapping))
            radians = np.deg2rad(deg)
            df["ddd_x_sin"] = np.sin(radians)
            df["ddd_x_cos"] = np.cos(radians)
            df[["ddd_x_sin","ddd_x_cos"]] = df[["ddd_x_sin","ddd_x_cos"]].fillna(0.0)
            return df
        
        df = encode_wind(df)
        
        # Rolling RR_rolling3
        df["RR_rolling3"] = df["RR"].rolling(3, min_periods=1).mean()
        
        # Pilih kolom sesuai model features
        X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0)
        X_scaled = scaler.transform(X)
        
        # Prediksi
        df["prediction"] = model.predict(X_scaled)
        df["flood_label"] = df["prediction"].map({0:"Tidak", 1:"Banjir"})
        
        st.write("Hasil prediksi:")
        st.dataframe(df[["date"] + features + ["flood_label"]])
        
        # Download hasil prediksi
        df.to_csv("predictions.csv", index=False)
        st.download_button(
            label="Download hasil prediksi",
            data=open("predictions.csv","rb"),
            file_name="predictions.csv",
            mime="text/csv"
        )