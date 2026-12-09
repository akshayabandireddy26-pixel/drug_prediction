import torch
from torch import nn

class PathDSPFNN(nn.Module):
    def __init__(self, n_inputs: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, 1000), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(1000, 800), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(800, 500), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(500, 100), nn.ELU(), nn.Dropout(0.1),
            nn.Linear(100, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)
