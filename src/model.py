import torch
import torch.nn as nn
from typing import List


class MLPClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dims: List[int] = [128, 64, 32],
        num_classes: int = 2,
        dropout_rates: List[float] = [0.2, 0.2, 0.1]
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes

        if len(dropout_rates) != len(hidden_dims):
            raise ValueError(
                f"Length of dropout_rates ({len(dropout_rates)}) must match "
                f"length of hidden_dims ({len(hidden_dims)})"
            )

        layers = []
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rates[i]))
            prev_dim = hidden_dim

        self.hidden_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(prev_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden_layers(x)
        return self.output_layer(x)
