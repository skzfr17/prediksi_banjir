import pickle
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score

def evaluate_model(df: pd.DataFrame, model_path: str):
    print("[EVALUATION] Loading saved model...")

    with open(model_path, "rb") as f:
        saved = pickle.load(f)

    model = saved["model"]
    scaler = saved["scaler"]
    features = saved["features"]

    split_date = pd.to_datetime("2020-01-01")
    test = df[df["date"] >= split_date].copy()

    X_test = test[features]
    y_test = test["flood"]

    # ensure numeric and fill
    X_test = X_test.apply(pd.to_numeric, errors="coerce")
    X_test = X_test.fillna(X_test.median())

    # scaling
    X_test_s = scaler.transform(X_test)

    # predict
    y_pred = model.predict(X_test_s)

    print("[EVALUATION] Classification Report:")
    print(classification_report(y_test, y_pred))
    acc = accuracy_score(y_test, y_pred)
    print(f"[EVALUATION] Accuracy = {acc}")

    return classification_report(y_test, y_pred, output_dict=True)