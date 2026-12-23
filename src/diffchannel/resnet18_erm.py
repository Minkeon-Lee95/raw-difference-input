"""ResNet18-ERM with the 1-D ResNet18 of the UDTL repository."""
from .reproducibility import set_seed  # first, sets an environment variable for CUDA

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import third_party

LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-5
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 15                               # epochs


class ResNet18(nn.Module):
    def __init__(self, in_channels, n_classes):
        super().__init__()
        udtl = third_party.load("udtl/resnet18_1d.py", "udtl_resnet18_1d")
        self.features = udtl.ResNet(udtl.BasicBlock, [2, 2, 2, 2], in_channel=in_channels)
        # the input is short: stride 1 and no max pooling
        self.features.conv1.stride = (1,)
        self.features.maxpool = nn.Identity()
        self.fc = nn.Linear(512, n_classes)

    def embed(self, x):
        return self.features(x)

    def forward(self, x):
        return self.fc(self.embed(x))


def _batches(n, length):
    size = int(max(1, min(4096, 2.5e8 // (64 * max(1, int(length))))))
    return [slice(i, i + size) for i in range(0, n, size)]


def train(x_train, y_train, x_val, y_val, n_classes, seed, device):
    """Returns the weights with the highest macro-F1 on the validation files."""
    dev = torch.device(device)
    set_seed(seed)
    model = ResNet18(x_train.shape[1], n_classes).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    xt, yt = torch.from_numpy(x_train).to(dev), torch.from_numpy(y_train).to(dev)
    yv = torch.from_numpy(y_val).to(dev)
    rng = np.random.default_rng(seed)
    best_f1, best_loss, best_epoch, best_state = -1.0, float("inf"), 0, None
    lowest_loss, waited, last = float("inf"), 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = rng.permutation(len(x_train))
        for b in range(0, len(order), BATCH_SIZE):
            index = torch.from_numpy(order[b:b + BATCH_SIZE]).to(dev)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xt[index]), yt[index])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(torch.from_numpy(x_val[s]).to(dev)) for s in _batches(len(x_val), x_val.shape[-1])], dim=0)
            loss_val = float(F.cross_entropy(logits.float(), yv))
            predicted = logits.argmax(dim=1).cpu().numpy()
        f1 = float(f1_score(y_val, predicted, average="macro", zero_division=0))
        last = epoch
        # equal macro-F1: lower loss
        if f1 > best_f1 or (f1 == best_f1 and loss_val < best_loss):
            best_f1, best_loss, best_epoch = f1, loss_val, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if loss_val < lowest_loss:
            lowest_loss, waited = loss_val, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_epoch": best_epoch, "last_epoch": last, "best_validation_f1": best_f1}


def embed(model, x):
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        return torch.cat([model.embed(torch.from_numpy(x[s]).to(dev)).float() for s in _batches(len(x), x.shape[-1])], dim=0)


def last_layer(model):
    return model.fc
