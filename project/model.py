"""Baseline model for keyword spotting: small CNN on (1, 40, 98) log-Mel input."""
from torch import nn


def conv_bn_relu(c_in, c_out):
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]


class KWSBaselineCNN(nn.Module):
    """3 conv blocks + global average pooling, ~57k parameters."""

    def __init__(self, n_classes=12):
        super().__init__()
        self.net = nn.Sequential(
            *conv_bn_relu(1, 32), nn.MaxPool2d(2),       # 40x98 -> 20x49
            *conv_bn_relu(32, 64), nn.MaxPool2d(2),      # -> 10x24
            *conv_bn_relu(64, 64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)