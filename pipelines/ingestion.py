import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    print("[INGESTION] Loading data from", path)
    df = pd.read_csv(path, sep=";", dtype=str)
    df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)
    df = df.replace({',': '.'}, regex=True)
    print("[INGESTION] Loaded shape:", df.shape)
    return df