import torch
from torch import nn

class Classifier(nn.Module):
    """Binary classifier for a synthetic two-feature demonstration dataset."""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)
