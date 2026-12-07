import pytest

from src.config import INPUT_DIM
from src.dataset import prepare_dataloaders
from src.train import train_single_config


@pytest.mark.parametrize("window_size", [30, 50])
def test_prepare_dataloaders_respects_window_size(window_size):
    train_loader, val_loader, test_loader = prepare_dataloaders(
        batch_size=32, window_size=window_size
    )

    X_tr, y_tr = next(iter(train_loader))
    X_va, y_va = next(iter(val_loader))
    X_te, y_te = next(iter(test_loader))

    assert X_tr.shape[1:] == (window_size, INPUT_DIM)
    assert X_va.shape[1:] == (window_size, INPUT_DIM)
    assert X_te.shape[1:] == (window_size, INPUT_DIM)
    assert len(y_tr) == len(X_tr)
    assert len(y_va) == len(X_va)
    assert len(y_te) == len(X_te)


def test_train_single_config_does_not_leak_test_metrics():
    res = train_single_config(
        window_size=30,
        d_model=16,
        num_layers=1,
        n_heads=2,
        epochs=1,
        patience=1,
        save_path=None,
    )
    assert "val_rmse" in res
    assert "test_rmse" not in res
    assert "nasa_score" not in res
