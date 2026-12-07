import json
import mlflow
import numpy as np
import torch
import torch.nn as nn

from src.config import (
    MODELS_DIR, INPUT_DIM, D_MODEL, N_HEADS, D_FF, NUM_LAYERS,
    DROPOUT, WINDOW_SIZE, BATCH_SIZE, LEARNING_RATE, EPOCHS, RANDOM_SEED
)
from src.dataset import prepare_dataloaders
from src.mlflow_utils import configure_mlflow, get_reproducibility_tags
from src.transformer import TimeSeriesTransformer
from src.metrics import compute_rmse, compute_nasa_score, evaluate_predictions


def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    preds_list, targets_list = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            total_loss += loss.item() * len(X_batch)
            preds_list.append(preds.cpu().numpy())
            targets_list.append(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_pred = np.concatenate(preds_list)
    y_true = np.concatenate(targets_list)
    return avg_loss, y_true, y_pred


def train_single_config(
    window_size: int = WINDOW_SIZE,
    d_model: int = D_MODEL,
    num_layers: int = NUM_LAYERS,
    n_heads: int = N_HEADS,
    dropout: float = DROPOUT,
    lr: float = LEARNING_RATE,
    epochs: int = EPOCHS,
    patience: int = 12,
    save_path=None
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    train_loader, val_loader, _ = prepare_dataloaders(window_size=window_size)

    model = TimeSeriesTransformer(
        input_dim=INPUT_DIM,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_model * 4,
        num_layers=num_layers,
        dropout=dropout,
        pooling="mean"
    ).to(device)

    # HuberLoss (SmoothL1Loss) est plus robuste aux valeurs extrêmes de RUL que MSE
    criterion = nn.HuberLoss(delta=10.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    best_val_rmse = float("inf")
    epochs_no_improve = 0
    history = {"train_rmse": [], "val_rmse": []}

    configure_mlflow()
    run_name = f"Transformer_L{window_size}_d{d_model}_N{num_layers}"
    model_config = {
        "window_size": window_size,
        "input_dim": INPUT_DIM,
        "d_model": d_model,
        "n_heads": n_heads,
        "d_ff": d_model * 4,
        "num_layers": num_layers,
        "dropout": dropout,
        "pooling": "mean",
        "learning_rate": lr,
        "batch_size": BATCH_SIZE,
        "max_epochs": epochs,
        "patience": patience,
        "random_seed": RANDOM_SEED,
    }

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(get_reproducibility_tags("transformer"))
        mlflow.log_params(model_config)

        for epoch in range(1, epochs + 1):
            model.train()
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            _, y_tr, p_tr = evaluate_loader(model, train_loader, criterion, device)
            _, y_va, p_va = evaluate_loader(model, val_loader, criterion, device)

            train_rmse = compute_rmse(y_tr, p_tr)
            val_rmse = compute_rmse(y_va, p_va)
            history["train_rmse"].append(train_rmse)
            history["val_rmse"].append(val_rmse)

            mlflow.log_metrics({"train_rmse": train_rmse, "val_rmse": val_rmse}, step=epoch)
            scheduler.step(val_rmse)

            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                epochs_no_improve = 0
                if save_path is not None:
                    torch.save(model.state_dict(), save_path)
            else:
                epochs_no_improve += 1

            if epoch % 10 == 0 or epoch == 1:
                print(f"  Epoch {epoch:02d}/{epochs} | Train RMSE: {train_rmse:.3f} | Val RMSE: {val_rmse:.3f}")

            if epochs_no_improve >= patience:
                print(f"  -> Early stopping déclenché à l'époque {epoch} (Meilleur Val RMSE: {best_val_rmse:.3f})")
                break

        mlflow.log_metric("best_val_rmse", best_val_rmse)
        mlflow.log_dict(model_config, "model_config.json")
        mlflow.log_dict(history, "training_history.json")
        if save_path is not None and save_path.exists():
            mlflow.log_artifact(str(save_path), artifact_path="weights")

    return {
        "window_size": window_size,
        "d_model": d_model,
        "num_layers": num_layers,
        "val_rmse": best_val_rmse,
        "history": history,
        "run_id": run.info.run_id,
    }


def run_hyperparameter_tuning():
    """Teste méthodiquement L in {30, 50}, d_model in {64, 128}, N in {2, 3}."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_overall_val = float("inf")
    best_cfg = None
    best_run_id = None
    results = []

    configs = [
        {"window_size": 30, "d_model": 64,  "num_layers": 2},
        {"window_size": 30, "d_model": 64,  "num_layers": 3},
        {"window_size": 30, "d_model": 128, "num_layers": 2},
        {"window_size": 50, "d_model": 64,  "num_layers": 2},
        {"window_size": 50, "d_model": 128, "num_layers": 2},
        {"window_size": 50, "d_model": 128, "num_layers": 3},
    ]

    temp_weights = MODELS_DIR / "temp_transformer.pth"
    best_weights = MODELS_DIR / "best_transformer.pth"

    for idx, cfg in enumerate(configs, 1):
        print(f"\n[{idx}/{len(configs)}] Test Config : L={cfg['window_size']}, d_model={cfg['d_model']}, N={cfg['num_layers']}")
        res = train_single_config(
            window_size=cfg["window_size"],
            d_model=cfg["d_model"],
            num_layers=cfg["num_layers"],
            save_path=temp_weights
        )
        print(f"  => Best Val RMSE: {res['val_rmse']:.4f}")
        results.append({k: v for k, v in res.items() if k != "history"})

        # Sélection basée STRICTEMENT sur la validation (jamais sur le test !)
        if res["val_rmse"] < best_overall_val:
            best_overall_val = res["val_rmse"]
            best_cfg = cfg
            best_run_id = res["run_id"]
            torch.save(torch.load(temp_weights), best_weights)

    if temp_weights.exists():
        temp_weights.unlink()

    with open(MODELS_DIR / "best_transformer_config.json", "w") as f:
        json.dump(best_cfg, f, indent=4)

    print("\n" + "=" * 65)
    print("RÉCAPITULATIF DU TUNING (VALIDATION UNIQUEMENT)")
    print("=" * 65)
    for r in results:
        print(f"L={r['window_size']} | d_model={r['d_model']:3d} | N={r['num_layers']} "
              f"-> Val RMSE: {r['val_rmse']:.3f}")
    print(f"\nMeilleure configuration retenue (sur Val) : {best_cfg} (Val RMSE: {best_overall_val:.3f})")

    # Évaluation finale UNIQUE sur le jeu de test indépendant FD001
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = prepare_dataloaders(window_size=best_cfg["window_size"])
    best_model = TimeSeriesTransformer(
        input_dim=INPUT_DIM,
        d_model=best_cfg["d_model"],
        n_heads=N_HEADS,
        d_ff=best_cfg["d_model"] * 4,
        num_layers=best_cfg["num_layers"],
        dropout=DROPOUT,
        pooling="mean"
    ).to(device)
    best_model.load_state_dict(torch.load(best_weights, map_location=device))
    criterion = nn.HuberLoss(delta=10.0)
    _, y_test, y_pred = evaluate_loader(best_model, test_loader, criterion, device)
    final_metrics = evaluate_predictions(y_test, y_pred, model_name="Custom Transformer (Best Val)")

    if best_run_id is not None:
        with mlflow.start_run(run_id=best_run_id):
            mlflow.set_tag("selected_best_val", "true")
            mlflow.log_metrics({
                "test_rmse": final_metrics["rmse"],
                "nasa_s_score": final_metrics["nasa_score"],
            })
            mlflow.log_dict(final_metrics, "final_test_metrics.json")
            mlflow.log_artifact(str(best_weights), artifact_path="best_model")
            mlflow.log_artifact(str(MODELS_DIR / "best_transformer_config.json"), artifact_path="best_model")

    return final_metrics


if __name__ == "__main__":
    run_hyperparameter_tuning()