import numpy as np
from src.baseline import BaselineTrainer


def test_baseline_logistic_regression():
    np.random.seed(42)
    X_train = np.random.rand(100, 8)
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 8)
    y_test = np.random.randint(0, 2, 20)

    trainer = BaselineTrainer(random_seed=42)
    metrics = trainer.train_logistic_regression(X_train, y_train, X_test, y_test)

    assert 'macro_f1' in metrics
    assert 'macro_precision' in metrics
    assert 'macro_recall' in metrics
    assert 'accuracy' in metrics


def test_baseline_random_forest():
    np.random.seed(42)
    X_train = np.random.rand(100, 8)
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 8)
    y_test = np.random.randint(0, 2, 20)

    trainer = BaselineTrainer(random_seed=42)
    metrics = trainer.train_random_forest(X_train, y_train, X_test, y_test)

    assert 'macro_f1' in metrics


def test_compare_with_mlp():
    np.random.seed(42)
    X_train = np.random.rand(100, 8)
    y_train = np.random.randint(0, 2, 100)
    X_test = np.random.rand(20, 8)
    y_test = np.random.randint(0, 2, 20)

    trainer = BaselineTrainer(random_seed=42)
    trainer.train_logistic_regression(X_train, y_train, X_test, y_test)
    trainer.train_random_forest(X_train, y_train, X_test, y_test)

    mlp_metrics = {'macro_f1': 0.95, 'macro_precision': 0.94, 'macro_recall': 0.96, 'accuracy': 0.99}
    comparison = trainer.compare_with_mlp(mlp_metrics)

    assert comparison.shape[0] == 3
    assert list(comparison.index) == ['Logistic Regression', 'Random Forest', 'MLP (PyTorch)']
