import mlflow
import numpy as np
import torch
import torch.nn as nn
from xgboost import XGBRegressor

from src.config import MODELS_DIR, INPUT_DIM, RANDOM_SEED, LEARNING_RATE, EPOCHS
from src.dataset import prepare_dataloaders
from src.metrics import evaluate_predictions
from src.mlflow_utils import configure_mlflow, get_reproducibility_tags


# ==========================================
# 1. BASELINE ML TABULAIRE : XGBOOST
# ==========================================
def train_and_eval_xgboost(train_loader, val_loader, test_loader):
    """Aplatit les fenêtres (N, 30, 14) -> (N, 420) et entraîne un XGBRegressor."""
    X_train = train_loader.dataset.X.numpy().reshape(len(train_loader.dataset), -1)
    y_train = train_loader.dataset.y.numpy()

    X_val = val_loader.dataset.X.numpy().reshape(len(val_loader.dataset), -1)
    y_val = val_loader.dataset.y.numpy()

    X_test = test_loader.dataset.X.numpy().reshape(len(test_loader.dataset), -1)
    y_test = test_loader.dataset.y.numpy()

    configure_mlflow()
    window_size = int(train_loader.dataset.X.shape[1])
    xgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_SEED,
        "early_stopping_rounds": 30,
        "window_size": window_size,
        "flattened_input_dim": int(X_train.shape[1]),
    }

    with mlflow.start_run(run_name="XGBoost_Baseline"):
        mlflow.set_tags(get_reproducibility_tags("xgboost"))
        mlflow.log_params(xgb_params)

        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            early_stopping_rounds=30,
            n_jobs=-1
        )

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / "xgboost_baseline.json"
        model.save_model(model_path)

        y_pred = model.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred, model_name="XGBoost (Flattened Window)")

        mlflow.log_metrics({
            "test_rmse": metrics["rmse"],
            "nasa_s_score": metrics["nasa_score"],
        })
        if hasattr(model, "best_iteration") and model.best_iteration is not None:
            mlflow.log_metric("best_iteration", int(model.best_iteration))
        mlflow.log_artifact(str(model_path), artifact_path="model")

    return metrics


# ==========================================
# 2. BASELINE DL SÉQUENTIEL : LSTM
# ==========================================
class LSTMBaseline(nn.Module):
    def __init__(self, input_dim: int = INPUT_DIM, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x : (batch_size, seq_len=30, input_dim=14)
        out, _ = self.lstm(x)
        # On extrait la représentation du dernier pas de temps (cycle t)
        last_step = out[:, -1, :]
        return self.fc(last_step).squeeze(-1)


def train_and_eval_lstm(train_loader, val_loader, test_loader):
    """Entraîne le modèle LSTM sur GPU/CPU et l'évalue sur test_FD001."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nEntraînement du LSTM sur : {device}")

    torch.manual_seed(RANDOM_SEED)
    model = LSTMBaseline(input_dim=INPUT_DIM, hidden_dim=64, num_layers=2, dropout=0.2).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_model_path = MODELS_DIR / "lstm_baseline.pth"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    configure_mlflow()
    lstm_params = {
        "input_dim": INPUT_DIM,
        "hidden_dim": 64,
        "num_layers": 2,
        "dropout": 0.2,
        "learning_rate": LEARNING_RATE,
        "max_epochs": EPOCHS,
        "batch_size": train_loader.batch_size,
        "window_size": int(train_loader.dataset.X.shape[1]),
        "random_seed": RANDOM_SEED,
    }

    with mlflow.start_run(run_name="LSTM_Baseline"):
        mlflow.set_tags(get_reproducibility_tags("lstm"))
        mlflow.log_params(lstm_params)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(X_batch)
            train_loss /= len(train_loader.dataset)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    preds = model(X_batch)
                    loss = criterion(preds, y_batch)
                    val_loss += loss.item() * len(X_batch)
            val_loss /= len(val_loader.dataset)

            train_rmse = float(np.sqrt(train_loss))
            val_rmse = float(np.sqrt(val_loss))
            mlflow.log_metrics({"train_rmse": train_rmse, "val_rmse": val_rmse}, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_path)

            if epoch % 10 == 0 or epoch == 1:
                print(f"Epoch {epoch:02d}/{EPOCHS} | Train RMSE: {train_rmse:.3f} | Val RMSE: {val_rmse:.3f}")

        # Évaluation finale avec les meilleurs poids sauvegardés
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                preds = model(X_batch).cpu().numpy()
                all_preds.append(preds)
                all_targets.append(y_batch.numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_targets)
        metrics = evaluate_predictions(y_true, y_pred, model_name="LSTM Baseline (2 layers)")

        mlflow.log_metrics({
            "best_val_rmse": float(np.sqrt(best_val_loss)),
            "test_rmse": metrics["rmse"],
            "nasa_s_score": metrics["nasa_score"],
        })
        mlflow.log_artifact(str(best_model_path), artifact_path="model")

    return metrics


if __name__ == "__main__":
    train_loader, val_loader, test_loader = prepare_dataloaders()
    xgb_res = train_and_eval_xgboost(train_loader, val_loader, test_loader)
    lstm_res = train_and_eval_lstm(train_loader, val_loader, test_loader)