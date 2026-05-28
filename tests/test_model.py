import torch
from src.model import MLPClassifier


def test_model_initialization():
    model = MLPClassifier(input_dim=8, hidden_dims=[128, 64, 32], num_classes=2)
    assert model.input_dim == 8
    assert model.num_classes == 2


def test_model_forward_pass():
    model = MLPClassifier()
    input_tensor = torch.randn(32, 8)
    output = model(input_tensor)
    assert output.shape == (32, 2)
    assert not torch.isnan(output).any()
