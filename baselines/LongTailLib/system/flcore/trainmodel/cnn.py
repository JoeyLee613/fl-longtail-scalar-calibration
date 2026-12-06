"""Lightweight CNN backbone returning (feature, logit).

main.py already references ``flcore.trainmodel.cnn.CNN_FeatureOutput`` for the
CNN + CCVR combination, but the module was never shipped in the upstream
repository.  This file provides it so that every post-hoc classifier-calibration
method (CCVR, ASC, ...) can share one backbone with ``feature_dim`` features.

The architecture mirrors a compact 3-layer CNN with 256-d penultimate features,
which keeps CPU-only runs tractable (ResNet8 is ~18x slower per step).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN_FeatureOutput(nn.Module):
    def __init__(self, num_classes=10, feature_dim=256):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.fc1 = nn.Linear(64 * 4 * 4, feature_dim)
        # ``fc`` is the name the framework's get_classifier/set_classifier expects
        self.fc = nn.Linear(feature_dim, num_classes)

    def features(self, x):
        h = self.body(x).flatten(1)
        return F.relu(self.fc1(h))

    @property
    def classifier(self):
        """Alias used by some algorithms (e.g. FedYoYo) expecting ``.classifier``."""
        return self.fc

    @classifier.setter
    def classifier(self, value):
        self.fc = value

    def forward(self, x):
        feature = self.features(x)
        return feature, self.fc(feature)
