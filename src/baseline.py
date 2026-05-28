import json
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


class BaselineTrainer:
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.models = {}
        self.results = {}

    def train_logistic_regression(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
        class_weights: Optional[dict] = None
    ) -> Dict[str, float]:
        model = LogisticRegression(
            max_iter=1000,
            class_weight=class_weights or 'balanced',
            random_state=self.random_seed,
            solver='lbfgs',
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            'macro_f1': f1_score(y_test, y_pred, average='macro'),
            'macro_precision': precision_score(y_test, y_pred, average='macro'),
            'macro_recall': recall_score(y_test, y_pred, average='macro'),
            'accuracy': accuracy_score(y_test, y_pred)
        }

        self.models['logistic_regression'] = model
        self.results['logistic_regression'] = metrics
        return metrics

    def train_random_forest(
        self, X_train: np.ndarray, y_train: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
        class_weights: Optional[dict] = None
    ) -> Dict[str, float]:
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight=class_weights or 'balanced',
            random_state=self.random_seed,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = {
            'macro_f1': f1_score(y_test, y_pred, average='macro'),
            'macro_precision': precision_score(y_test, y_pred, average='macro'),
            'macro_recall': recall_score(y_test, y_pred, average='macro'),
            'accuracy': accuracy_score(y_test, y_pred)
        }

        self.models['random_forest'] = model
        self.results['random_forest'] = metrics
        return metrics

    def compare_with_mlp(self, mlp_metrics: Dict[str, float]) -> pd.DataFrame:
        comparison = pd.DataFrame({
            'Logistic Regression': self.results.get('logistic_regression', {}),
            'Random Forest': self.results.get('random_forest', {}),
            'MLP (PyTorch)': mlp_metrics
        }).T
        return comparison

    def save_results(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.results, f, indent=2)
