import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_RAW_DIR, DATA_PROCESSED_DIR, ALL_COLS, USEFUL_SENSORS,
    RUL_CAP, WINDOW_SIZE, VAL_RATIO, RANDOM_SEED, BATCH_SIZE
)


class CMAPSSDataset(Dataset):
    """Dataset PyTorch encapsulant les fenêtres glissantes (N, L, 14) et les cibles RUL (N,)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def add_rul_target(df: pd.DataFrame, rul_cap: int = RUL_CAP) -> pd.DataFrame:
    """Calcule RUL(t) = T_max - t pour chaque moteur et applique le plafonnement à 125."""
    max_cycles = df.groupby("unit_id")["time_cycles"].transform("max")
    df = df.copy()
    df["RUL"] = (max_cycles - df["time_cycles"]).clip(upper=rul_cap)
    return df


def create_sliding_windows(df: pd.DataFrame, feature_cols: list, window_size: int):
    """Découpe chaque moteur du jeu d'entraînement/validation en fenêtres de taille (L, 14)."""
    X_list, y_list = [], []
    for _, group in df.groupby("unit_id"):
        data_array = group[feature_cols].values
        rul_array = group["RUL"].values

        if len(data_array) >= window_size:
            for i in range(len(data_array) - window_size + 1):
                X_list.append(data_array[i : i + window_size])
                y_list.append(rul_array[i + window_size - 1])

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def create_test_windows(df_test: pd.DataFrame, df_rul: pd.DataFrame, feature_cols: list, window_size: int, rul_cap: int):
    """Extrait uniquement la DERNIÈRE fenêtre de 30 cycles pour chacun des 100 moteurs de test."""
    X_test, y_test = [], []
    for unit_id, group in df_test.groupby("unit_id"):
        data_array = group[feature_cols].values
        # Si un moteur de test a moins de 30 cycles, on pad au début avec sa première mesure
        if len(data_array) < window_size:
            pad_len = window_size - len(data_array)
            pad = np.repeat(data_array[0:1], pad_len, axis=0)
            window = np.vstack([pad, data_array])
        else:
            window = data_array[-window_size:]

        X_test.append(window)
        true_rul = min(df_rul.iloc[unit_id - 1]["RUL"], rul_cap)
        y_test.append(true_rul)

    return np.array(X_test, dtype=np.float32), np.array(y_test, dtype=np.float32)


def prepare_dataloaders(batch_size: int = BATCH_SIZE, window_size: int = WINDOW_SIZE):
    """Exécute tout le pipeline Phase 2 et retourne train_loader, val_loader, test_loader."""
    # 1. Chargement brut
    df_train_raw = pd.read_csv(DATA_RAW_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS)
    df_test_raw = pd.read_csv(DATA_RAW_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS)
    df_rul = pd.read_csv(DATA_RAW_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])

    # 2. Calcul du RUL plafonné à 125 sur le train
    df_train_raw = add_rul_target(df_train_raw, rul_cap=RUL_CAP)

    # 3. Séparation Train / Validation par unit_id (80 moteurs train, 20 moteurs val)
    unit_ids = df_train_raw["unit_id"].unique()
    train_ids, val_ids = train_test_split(unit_ids, test_size=VAL_RATIO, random_state=RANDOM_SEED)

    df_train = df_train_raw[df_train_raw["unit_id"].isin(train_ids)].copy()
    df_val = df_train_raw[df_train_raw["unit_id"].isin(val_ids)].copy()

    # 4. Normalisation MinMax [-1, 1] ajustée UNIQUEMENT sur df_train
    scaler = MinMaxScaler(feature_range=(-1, 1))
    df_train[USEFUL_SENSORS] = scaler.fit_transform(df_train[USEFUL_SENSORS])
    df_val[USEFUL_SENSORS] = scaler.transform(df_val[USEFUL_SENSORS])
    df_test_raw[USEFUL_SENSORS] = scaler.transform(df_test_raw[USEFUL_SENSORS])

    # Sauvegarde du scaler pour le futur dashboard Streamlit
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_PROCESSED_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    # 5. Création des séquences (Sliding Window)
    X_train, y_train = create_sliding_windows(df_train, USEFUL_SENSORS, WINDOW_SIZE)
    X_val, y_val = create_sliding_windows(df_val, USEFUL_SENSORS, WINDOW_SIZE)
    X_test, y_test = create_test_windows(df_test_raw, df_rul, USEFUL_SENSORS, WINDOW_SIZE, RUL_CAP)

    print(f"X_train : {X_train.shape} | y_train : {y_train.shape}")
    print(f"X_val   : {X_val.shape} | y_val   : {y_val.shape}")
    print(f"X_test  : {X_test.shape} | y_test  : {y_test.shape}")

    # 6. DataLoaders PyTorch
    train_loader = DataLoader(CMAPSSDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(CMAPSSDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(CMAPSSDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test rapide du pipeline
    prepare_dataloaders()