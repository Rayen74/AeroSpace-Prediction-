from pathlib import Path

# Chemins du projet
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Colonnes officielles NASA CMAPSS
ALL_COLS = (
    ["unit_id", "time_cycles"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Les 14 capteurs informatifs retenus pour FD001 (après suppression des 3 settings et 7 capteurs constants)
USEFUL_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21"
]

# Paramètres de prétraitement (Phase 2)
RUL_CAP = 125          # Plafonnement métier (Piecewise Linear RUL)
WINDOW_SIZE = 30       # Taille de la fenêtre glissante (L = 30 cycles)
VAL_RATIO = 0.2        # 20% des moteurs d'entraînement gardés pour la validation
RANDOM_SEED = 42

# Hyperparamètres du Custom Transformer (Phase 4)
INPUT_DIM = len(USEFUL_SENSORS)  # 14 capteurs
D_MODEL = 64
N_HEADS = 4
D_FF = 256
NUM_LAYERS = 2
DROPOUT = 0.1

# Paramètres d'entraînement
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 50