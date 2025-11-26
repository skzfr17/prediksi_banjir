import pandas as pd
import pickle
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

FEATURES = [
    "Tn", "Tx", "Tavg",
    "RH_avg",
    "RR",
    "ss",
    "ff_x", "ddd_x", "ff_avg",
    "RR_lag1", "RR_lag2", "RR_lag3"
]

TARGET = "flood"

def train_model(df: pd.DataFrame, model_path: str):
    print("[TRAINING] Starting training...")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    split_date = pd.to_datetime("2020-01-01")
    train = df[df["date"] < split_date].copy()
    test  = df[df["date"] >= split_date].copy()

    X_train = train[FEATURES].copy()
    y_train = train[TARGET].copy()
    X_test  = test[FEATURES].copy()
    y_test  = test[TARGET].copy()

    # Pastikan numeric
    X_train = X_train.apply(pd.to_numeric, errors="coerce").fillna(X_train.median())
    X_test  = X_test.apply(pd.to_numeric, errors="coerce").fillna(X_train.median())

    # Scaling
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # SMOTE
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train_s, y_train)

    # XGBoost
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    model.fit(X_train_res, y_train_res)

    # Save model + scaler + features
    saved_obj = {"model": model, "scaler": scaler, "features": FEATURES}
    with open(model_path, "wb") as f:
        pickle.dump(saved_obj, f)

    print(f"[TRAINING] Model saved to: {model_path}")

    # Optional: simpan test set
    test.to_csv("data/test_set_for_eval.csv", index=False)

    return X_test_s, y_test