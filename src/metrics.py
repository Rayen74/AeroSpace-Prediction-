import numpy as np


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcule la racine de l'erreur quadratique moyenne (RMSE)."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def compute_nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calcule le score asymétrique officiel de la NASA (S-Score).
    d = y_pred - y_true :
      - d < 0 (prédiction précoce) : exp(-d / 13) - 1
      - d >= 0 (prédiction tardive / danger) : exp(d / 10) - 1
    Plus le score est bas, meilleur est le modèle.
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    diff = y_pred - y_true

    scores = np.where(
        diff < 0,
        np.exp(-diff / 13.0) - 1.0,
        np.exp(diff / 10.0) - 1.0
    )
    return float(np.sum(scores))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> dict:
    """Affiche et retourne un dictionnaire récapitulatif des métriques."""
    rmse = compute_rmse(y_true, y_pred)
    nasa_score = compute_nasa_score(y_true, y_pred)
    print(f"[{model_name}] Test RMSE: {rmse:.4f} cycles | NASA S-Score: {nasa_score:.2f}")
    return {"model": model_name, "rmse": rmse, "nasa_score": nasa_score}