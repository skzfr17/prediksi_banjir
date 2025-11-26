from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import pandas as pd
import os

from pipelines.ingestion import load_data
from pipelines.cleaning import clean_data
from pipelines.feature_engineering import create_features
from pipelines.training import train_model
from pipelines.evaluation import evaluate_model

# ==== PATH DI DALAM CONTAINER ====
BASE_PATH = "/usr/local/airflow/include"
DATA_PATH = f"{BASE_PATH}/data/df.csv"
STEP1_PATH = f"{BASE_PATH}/data/step1_raw.pkl"
STEP2_PATH = f"{BASE_PATH}/data/step2_clean.pkl"
STEP3_PATH = f"{BASE_PATH}/data/step3_features.pkl"
MODEL_PATH = f"{BASE_PATH}/model/model.pkl"

# Pastikan folder ada di container
os.makedirs(f"{BASE_PATH}/data", exist_ok=True)
os.makedirs(f"{BASE_PATH}/model", exist_ok=True)

# ==== DAG ====
with DAG(
    dag_id="ml_flood_pipeline_daily",
    start_date=datetime(2024, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={
        "retries": 1,
        "retry_delay": timedelta(minutes=2),
    },
    tags=["ml", "flood", "pipeline"]
) as dag:

    # ==== TASK FUNCTIONS ====
    def run_ingestion():
        if os.path.exists(DATA_PATH):
            df = load_data(DATA_PATH)
            df.to_pickle(STEP1_PATH)
            print(f"[INGESTION] Step1 saved: {STEP1_PATH}")
        else:
            raise FileNotFoundError(f"[INGESTION] {DATA_PATH} tidak ditemukan!")

    def run_cleaning():
        df = pd.read_pickle(STEP1_PATH)
        df = clean_data(df)
        df.to_pickle(STEP2_PATH)
        print(f"[CLEANING] Step2 saved: {STEP2_PATH}")

    def run_feature_engineering():
        df = pd.read_pickle(STEP2_PATH)
        df = create_features(df)
        df.to_pickle(STEP3_PATH)
        print(f"[FEATURE ENGINEERING] Step3 saved: {STEP3_PATH}")

    def run_training():
        df = pd.read_pickle(STEP3_PATH)
        # Ambil fitur otomatis dari create_features (exclude date & target)
        FEATURES = [c for c in df.columns if c not in ["date", "flood"]]
        train_model(df[["date"] + FEATURES + ["flood"]], MODEL_PATH)
        print(f"[TRAINING] Model saved in container: {MODEL_PATH}")

    def run_evaluation():
        df = pd.read_pickle(STEP3_PATH)
        evaluate_model(df, MODEL_PATH)
        print(f"[EVALUATION] Evaluation done using model in container: {MODEL_PATH}")

    # ==== TASK OPERATORS ====
    ingestion = PythonOperator(task_id="ingestion", python_callable=run_ingestion)
    cleaning = PythonOperator(task_id="cleaning", python_callable=run_cleaning)
    feature_engineering = PythonOperator(task_id="feature_engineering", python_callable=run_feature_engineering)
    training = PythonOperator(task_id="training", python_callable=run_training)
    evaluation = PythonOperator(task_id="evaluation", python_callable=run_evaluation)

    # ==== DAG FLOW ====
    ingestion >> cleaning >> feature_engineering >> training >> evaluation