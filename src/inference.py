import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.model import MLPClassifier


class ModelInference:
    def __init__(self, model_path: str, scaler_params_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = self.load_model(model_path)
        self.scaler_mean, self.scaler_scale = self.load_scaler_params(scaler_params_path)

    def load_model(self, path: str) -> MLPClassifier:
        checkpoint = torch.load(path, map_location=self.device)
        model = MLPClassifier()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        return model

    def load_scaler_params(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        with open(path, 'r') as f:
            params = json.load(f)
        return np.array(params['mean']), np.array(params['scale'])

    def normalize(self, features: np.ndarray) -> np.ndarray:
        return (features - self.scaler_mean) / self.scaler_scale

    def predict(self, features: np.ndarray):
        features_scaled = self.normalize(features.reshape(1, -1))
        with torch.no_grad():
            input_tensor = torch.FloatTensor(features_scaled).to(self.device)
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probs, dim=1).item()
            confidence = probs[0, predicted_class].item()
        return predicted_class, confidence
