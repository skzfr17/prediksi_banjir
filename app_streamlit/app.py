import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ==== Load model ====
MODEL_PATH = "C:/Users/bayyi/OneDrive/Documents/AI COMPUTING/projek_banjir/include/model/model.pkl"
with open(MODEL_PATH, "rb") as f:
    saved = pickle.load(f)
model = saved["model"]
scaler = saved["scaler"]
features = saved["features"]

st.title("Flood Prediction Inference")
st.write("Input data manual atau upload CSV, prediksi akan langsung muncul di dashboard.")

# ==== Session state untuk menyimpan semua data ====
if "data_all" not in st.session_state:
    st.session_state.data_all = pd.DataFrame()

# ==== Upload CSV ====
st.subheader("Upload CSV (Opsional)")
uploaded_file = st.file_uploader("Pilih file CSV", type="csv")
if uploaded_file is not None:
    df_csv = pd.read_csv(uploaded_file)
    required_cols = ["date","Tn","Tx","Tavg","RH_avg","RR","ss","ff_x","ddd_x","ff_avg"]
    missing = [c for c in required_cols if c not in df_csv.columns]
    if missing:
        st.error(f"Kolom hilang di CSV: {missing}")
    else:
        # Pastikan date
        df_csv["date"] = pd.to_datetime(df_csv["date"], errors="coerce")
        st.session_state.data_all = pd.concat([st.session_state.data_all, df_csv], ignore_index=True)
        st.success("CSV berhasil ditambahkan!")

# ==== Input Manual ====
st.subheader("Input data baru")
with st.form(key="manual_input_form"):
    Tn = st.number_input("Tn (Temperatur minimum)", value=25.0, help="Suhu minimum harian dalam °C")
    Tx = st.number_input("Tx (Temperatur maksimum)", value=30.0, help="Suhu maksimum harian dalam °C")
    Tavg = st.number_input("Tavg (Temperatur rata-rata)", value=28.0, help="Rata-rata suhu harian dalam °C")
    RH_avg = st.number_input("RH_avg (Kelembaban rata-rata)", value=80.0, help="Rata-rata kelembaban relatif (%)")
    RR = st.number_input("RR (Curah hujan)", value=5.0, help="Jumlah curah hujan harian dalam mm")
    ss = st.number_input("ss (Sinar matahari)", value=200.0, help="Durasi penyinaran matahari harian dalam jam atau menit")
    ff_x = st.number_input("ff_x (Kecepatan angin)", value=3.0, help="Kecepatan angin rata-rata harian dalam m/s")
    ddd_x = st.selectbox(
        "ddd_x (Arah angin)", 
        ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"],
        help="Arah angin dominan harian"
    )
    ff_avg = st.number_input("ff_avg (Kecepatan angin rata-rata)", value=3.0, help="Kecepatan angin rata-rata harian dalam m/s")
    
    submit_manual = st.form_submit_button("Tambahkan & Prediksi")


if submit_manual:
    new_row = pd.DataFrame([{
        "date": pd.Timestamp.now(),
        "Tn": Tn, "Tx": Tx, "Tavg": Tavg,
        "RH_avg": RH_avg, "RR": RR, "ss": ss,
        "ff_x": ff_x, "ddd_x": ddd_x, "ff_avg": ff_avg
    }])
    st.session_state.data_all = pd.concat([st.session_state.data_all, new_row], ignore_index=True)
    st.success("Data manual berhasil ditambahkan!")

# ==== Proses prediksi semua data di session_state ====
if not st.session_state.data_all.empty:
    df = st.session_state.data_all.copy()
    df = df.sort_values("date").reset_index(drop=True)
    
    # Hitung RR_lag1,2,3
    df["RR_lag1"] = df["RR"].shift(1).fillna(0)
    df["RR_lag2"] = df["RR"].shift(2).fillna(0)
    df["RR_lag3"] = df["RR"].shift(3).fillna(0)
    
    # Encode wind
    mapping = {"N":0,"NNE":22.5,"NE":45,"ENE":67.5,"E":90,"ESE":112.5,"SE":135,"SSE":157.5,
               "S":180,"SSW":202.5,"SW":225,"WSW":247.5,"W":270,"WNW":292.5,"NW":315,"NNW":337.5}
    deg = pd.to_numeric(df["ddd_x"], errors="coerce").fillna(df["ddd_x"].map(mapping))
    radians = np.deg2rad(deg)
    df["ddd_x_sin"] = np.sin(radians)
    df["ddd_x_cos"] = np.cos(radians)
    
    # RR rolling 3
    df["RR_rolling3"] = df["RR"].rolling(3, min_periods=1).mean()
    
    # Pilih fitur & scaling
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0)
    X_scaled = scaler.transform(X)
    
    # Prediksi
    df["prediction"] = model.predict(X_scaled)
    df["flood_label"] = df["prediction"].map({0:"Tidak",1:"Banjir"})
    
    # Update session_state
    st.session_state.data_all = df
    
    # Ringkasan prediksi
    st.subheader("Ringkasan Prediksi")
    total = len(df)
    banjir = (df["prediction"]==1).sum()
    aman = (df["prediction"]==0).sum()
    st.write(f"Total Hari: {total}")
    st.write(f"Hari Banjir: {banjir}")
    st.write(f"Hari Aman: {aman}")
    
    # Tabel prediksi
    st.subheader("Detail Prediksi")
    st.dataframe(df[["date"] + features + ["flood_label"]])
    
    # Download hasil prediksi
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Hasil Prediksi",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )
