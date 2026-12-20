"""Keypoint Transformer with two possible stems.

stem="linear": each frame is projected on its own (the plain pose Transformer, SPOTER style).
stem="conv1d": two 1D convolutions over time first look at a few neighbouring frames together,
               which captures local motion before attention (the proposed hybrid).
"""
import torch
from torch import nn


class ConvStem(nn.Module):
    """Two 1D convolutions over time. The number of frames does not change."""

    def __init__(self, n_features, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(n_features, width, kernel_size=5, padding=2), nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1), nn.BatchNorm1d(width), nn.GELU())

    def forward(self, x):  # Conv1d wants (batch, features, frames)
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


class SignTransformer(nn.Module):
    def __init__(self, n_features, n_frames, n_classes, stem="conv1d", width=128, heads=4,
                 feedforward=256, layers=2, dropout=0.2):
        super().__init__()
        stems = {"linear": nn.Linear, "conv1d": ConvStem}
        self.stem = stems[stem](n_features, width)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, n_frames + 1, width))  # +1 for the CLS token
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(width, heads, feedforward, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.classify = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_classes))

    def forward(self, x):                                        # x: (batch, frames, features)
        frames = self.stem(x)                                    # (batch, frames, width)
        cls = self.cls_token.expand(len(x), -1, -1)
        tokens = torch.cat([cls, frames], dim=1) + self.position  # (batch, frames + 1, width)
        encoded = self.encoder(self.dropout(tokens))
        return self.classify(encoded[:, 0])                      # the CLS token summarises the clip
