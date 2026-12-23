"""Retraining of the last layer at 1-shot and above."""
import copy

import torch
import torch.nn.functional as F

from .reproducibility import set_seed

LEARNING_RATE, WEIGHT_DECAY = 1e-2, 1e-4
EPOCHS = 50


def retrain(layer, z_support, y_support, seed):
    set_seed(seed)
    layer = copy.deepcopy(layer)
    for p in layer.parameters():
        p.requires_grad_(True)
    layer.train()
    optimizer = torch.optim.Adam(layer.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    z = z_support.detach()
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(layer(z), y_support).backward()
        optimizer.step()
    return layer.eval()


def predict(layer, z):
    with torch.no_grad():
        return layer(z).argmax(dim=1).cpu().numpy().astype("int64")
