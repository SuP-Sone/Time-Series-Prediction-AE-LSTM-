import torch
import torch.nn as nn

class Prediction(nn.Module):
    def __init__(self, n_in, dp):
        super(Prediction, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(n_in, 128),
            nn.Dropout(dp),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.Dropout(dp),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.Dropout(dp),
            nn.ReLU(),
            nn.Linear(32, 24)
        )
        
    def forward(self, x):
        x = self.model(x)
        return x