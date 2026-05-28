import json
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


FEATURE_NAMES = [
    "Profile_mean", "Profile_stdev", "Profile_skewness", "Profile_kurtosis",
    "DM_mean", "DM_stdev", "DM_skewness", "DM_kurtosis",
]


class DataPreprocessor:
    def __init__(self, data_path: str, test_size: float = 0.2, random_seed: int = 42):
        self.data_path = data_path
        self.test_size = test_size
        self.random_seed = random_seed
        self.scaler_mean = None
        self.scaler_scale = None
        self.class_weights = None

    def load_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        df = pd.read_csv(self.data_path, sep=',', header=None)

        X = df.iloc[:, :8].values
        y = df.iloc[:, 8].values.astype(np.int64)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.random_seed
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=self.random_seed
        )

        return X_train, y_train, X_val, y_val, X_test, y_test

    def normalize(self, X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.scaler_mean = X_train.mean(axis=0)
        self.scaler_scale = X_train.std(axis=0)

        X_train_norm = (X_train - self.scaler_mean) / self.scaler_scale
        X_val_norm = (X_val - self.scaler_mean) / self.scaler_scale
        X_test_norm = (X_test - self.scaler_mean) / self.scaler_scale

        return X_train_norm, X_val_norm, X_test_norm

    def compute_class_weights(self, y_train: np.ndarray, smoothing: int = 1) -> torch.Tensor:
        class_counts = np.bincount(y_train)
        n_samples = len(y_train)
        n_classes = len(class_counts)
        raw_weights = n_samples / (n_classes * (class_counts + smoothing))
        raw_weights = np.clip(raw_weights, 0.1, 10.0)
        weights = raw_weights * n_classes / raw_weights.sum()
        return torch.FloatTensor(weights)

    def create_dataloaders(
        self,
        X_train: np.ndarray, y_train: np.ndarray,
        X_val: np.ndarray, y_val: np.ndarray,
        X_test: np.ndarray, y_test: np.ndarray,
        batch_size: int = 128
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.LongTensor(y_train))
        val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.LongTensor(y_val))
        test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    def save_scaler_params(self, path: str):
        with open(path, 'w') as f:
            json.dump({
                'mean': self.scaler_mean.tolist(),
                'scale': self.scaler_scale.tolist()
            }, f)

    @staticmethod
    def load_scaler_params(path: str) -> Tuple[np.ndarray, np.ndarray]:
        with open(path, 'r') as f:
            params = json.load(f)
        return np.array(params['mean']), np.array(params['scale'])
