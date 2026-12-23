"""ProtoNet."""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EMBEDDING = 64
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-5
SHOTS_TRAIN, QUERIES_TRAIN = 5, 10          # segments per class in an episode
VALIDATE_EVERY = 50                         # episodes
VALIDATION_EPISODES = 20
VALIDATION_SEED_OFFSET = 500000
MIN_IMPROVEMENT = 1e-3                      # smaller decreases do not reset the patience
PATIENCE = 500                              # episodes
MAX_EPISODES = 3000


class Encoder(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, EMBEDDING)

    def forward(self, x):
        return F.normalize(self.fc(self.net(x).squeeze(-1)), p=2, dim=1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def initialization_cycles(cfg, source, target):
    c = cfg["protonet_initialization"]
    return c["cycles"].get(f"{source}_{target}", c["cycles_default"])


def initial_encoder(cfg, seed, cycles, input_name, in_channels):
    c = cfg["protonet_initialization"]
    seed_everything(seed)
    n_values = cycles * c["values_per_cycle"] + c["values_before"][input_name]
    if n_values:
        # advance the generator so that the initial weights are those of the paper
        torch.empty(n_values).uniform_()
    return Encoder(in_channels)


def sample_episode(y, n_classes, seed):
    rng = np.random.default_rng(seed)
    support, query = [], []
    for k in range(n_classes):
        index = np.where(y == k)[0]
        if len(index) < SHOTS_TRAIN + QUERIES_TRAIN:
            raise ValueError(f"class {k} has {len(index)} segments; an episode requires {SHOTS_TRAIN + QUERIES_TRAIN}")
        pick = rng.choice(index, size=SHOTS_TRAIN + QUERIES_TRAIN, replace=False)
        support.append(pick[:SHOTS_TRAIN])
        query.append(pick[SHOTS_TRAIN:])
    return np.concatenate(support), np.concatenate(query)


def compute_prototypes(z, y, n_classes):
    return torch.cat([F.normalize(z[y == k].mean(dim=0, keepdim=True), p=2, dim=1) for k in range(n_classes)], dim=0)


def similarity(z, prototypes):
    # cosine similarity, used directly as logits
    return torch.matmul(F.normalize(z, p=2, dim=1), F.normalize(prototypes, p=2, dim=1).t())


def _validation_loss(model, x, y, support, query, n_classes):
    n_episodes, n_support = support.shape
    n_query = query.shape[1]
    model.eval()
    with torch.no_grad():
        # all validation episodes in one pass
        z = model(x[torch.cat([support.reshape(-1), query.reshape(-1)])])
        zs = z[:n_episodes * n_support].reshape(n_episodes, n_support, -1)
        zq = z[n_episodes * n_support:].reshape(n_episodes, n_query, -1)
        one_hot = F.one_hot(y[support], n_classes).to(zs.dtype)
        prototypes = torch.einsum("esc,esd->ecd", one_hot, zs) / one_hot.sum(dim=1).unsqueeze(-1)
        prototypes = F.normalize(prototypes, p=2, dim=-1)
        logits = torch.einsum("eqd,ecd->eqc", F.normalize(zq, p=2, dim=-1), prototypes)
        return float(F.cross_entropy(logits.reshape(-1, n_classes), y[query].reshape(-1)).item())


def train(model, x_train, y_train, x_val, y_val, n_classes, seed, device="cpu"):
    """Episodic training, returns the weights with the lowest validation loss."""
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    episodes = [sample_episode(y_val, n_classes, seed + VALIDATION_SEED_OFFSET + j) for j in range(VALIDATION_EPISODES)]
    support_t = torch.from_numpy(np.stack([e[0] for e in episodes]).astype(np.int64)).to(device)
    query_t = torch.from_numpy(np.stack([e[1] for e in episodes]).astype(np.int64)).to(device)
    best_state, best_loss, best_episode = None, float("inf"), 0
    reference_loss, waited, last = float("inf"), 0, MAX_EPISODES
    for episode in range(1, MAX_EPISODES + 1):
        support, query = sample_episode(y_train, n_classes, seed + episode)
        xs, ys = torch.from_numpy(x_train[support]).to(device), torch.from_numpy(y_train[support]).to(device)
        xq, yq = torch.from_numpy(x_train[query]).to(device), torch.from_numpy(y_train[query]).to(device)
        model.train()
        optimizer.zero_grad()
        zs, zq = model(xs), model(xq)
        loss = F.cross_entropy(similarity(zq, compute_prototypes(zs, ys, n_classes)), yq)
        loss.backward()
        optimizer.step()
        if episode % VALIDATE_EVERY == 0:
            value = _validation_loss(model, x_val_t, y_val_t, support_t, query_t, n_classes)
            if value < best_loss:
                best_loss, best_episode = value, episode
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if value < reference_loss - MIN_IMPROVEMENT:
                reference_loss, waited = value, 0
            else:
                waited += VALIDATE_EVERY
                if waited >= PATIENCE:
                    last = episode
                    break
    model.load_state_dict(best_state)
    return model, {"best_episode": best_episode, "last_episode": last, "best_validation_loss": best_loss}


def predict(model, x_reference, y_reference, x_query, n_classes, device="cpu"):
    model.eval()
    with torch.no_grad():
        # reference: training files at 0-shot, support segments from 1-shot on
        z_reference = model(torch.from_numpy(x_reference).to(device))
        z_query = model(torch.from_numpy(x_query).to(device))
        prototypes = compute_prototypes(z_reference, torch.from_numpy(y_reference).to(device), n_classes)
        return torch.argmax(similarity(z_query, prototypes), dim=1).cpu().numpy().astype(np.int64)
