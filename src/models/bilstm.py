"""Baseline: a bidirectional LSTM that reads the keypoints frame by frame."""
import torch
from torch import nn


class BiLSTM(nn.Module):
    def __init__(self, n_features, n_classes, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True, dropout=dropout)
        # 2 directions x 2 kinds of pooling (mean and max)
        self.classify = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):                      # x: (batch, frames, features)
        states, _ = self.lstm(self.project(x))  # (batch, frames, 2 x hidden)
        pooled = torch.cat([states.mean(dim=1), states.max(dim=1).values], dim=1)
        return self.classify(pooled)            # (batch, classes)
