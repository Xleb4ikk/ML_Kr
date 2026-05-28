import numpy as np
import pytest

from src.preprocessing import DataPreprocessor


def test_load_data_valid_files():
    preprocessor = DataPreprocessor("data/HTRU_2.csv", test_size=0.2)
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.load_data()

    assert X_train.shape[0] > 0
    assert X_val.shape[0] > 0
    assert X_test.shape[0] > 0

    assert X_train.shape[1] == 8
    assert X_val.shape[1] == 8
    assert X_test.shape[1] == 8

    assert y_train.min() >= 0 and y_train.max() <= 1
    assert y_val.min() >= 0 and y_val.max() <= 1
    assert y_test.min() >= 0 and y_test.max() <= 1


def test_normalize_features():
    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    X_val = np.array([[2, 3]])
    X_test = np.array([[4, 5]])

    preprocessor = DataPreprocessor("", test_size=0.2)
    X_train_norm, X_val_norm, X_test_norm = preprocessor.normalize(X_train, X_val, X_test)

    assert np.allclose(X_train_norm.mean(axis=0), 0, atol=1e-7)
    assert np.allclose(X_train_norm.std(axis=0), 1, atol=1e-7)


def test_compute_class_weights():
    y_train = np.array([0, 0, 0, 0, 1, 1])
    preprocessor = DataPreprocessor("", test_size=0.2)
    weights = preprocessor.compute_class_weights(y_train, smoothing=1)

    assert len(weights) == 2


def test_dataloader_creation():
    X = np.random.rand(1000, 8)
    y = np.random.randint(0, 2, 1000)

    preprocessor = DataPreprocessor("", test_size=0.2)
    train_loader, val_loader, test_loader = preprocessor.create_dataloaders(
        X, y, X, y, X, y, batch_size=128
    )

    batch = next(iter(train_loader))
    assert batch[0].shape[0] <= 128
    assert batch[0].shape[1] == 8


def test_save_load_scaler_params(tmp_path):
    preprocessor = DataPreprocessor("", test_size=0.2)
    X_train = np.array([[1, 2], [3, 4], [5, 6]])
    X_val = np.array([[2, 3]])
    X_test = np.array([[4, 5]])
    preprocessor.normalize(X_train, X_val, X_test)

    path = tmp_path / "scaler_params.json"
    preprocessor.save_scaler_params(str(path))

    mean_loaded, scale_loaded = DataPreprocessor.load_scaler_params(str(path))
    assert np.allclose(mean_loaded, preprocessor.scaler_mean)
    assert np.allclose(scale_loaded, preprocessor.scaler_scale)
