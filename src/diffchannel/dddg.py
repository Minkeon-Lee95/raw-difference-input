"""DDDG, trained with source-domain data only."""
from .reproducibility import set_seed  # first, sets an environment variable for CUDA

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from . import third_party

INPUT_LENGTH = 1024
EPOCHS = 100
LEARNING_RATE, WEIGHT_DECAY = 5e-4, 5e-5
BATCH_SIZE = 40
NOISE, TAU, T1 = 1, 0.01, 1
LAST_EPOCH_WITHOUT_MASK = 40                # counted from 0
EVALUATION_BATCH = 2048


# public code with the changes listed in third_party/README.md
def _load():
    return third_party.load("dddg/module.py", "dddg_module"), third_party.load("dddg/main.py", "dddg_main")


def expand(x):
    n_bands = x.shape[2]
    # repeat the bands up to 1024 values
    index = (np.arange(INPUT_LENGTH, dtype=np.int64) * n_bands) // INPUT_LENGTH
    return np.ascontiguousarray(x[:, :, index], dtype=np.float32)


class Model:
    def __init__(self, extractor, classifier):
        self.extractor, self.classifier = extractor.eval(), classifier.eval()

    def embed(self, x):
        return self.classifier.fc1(self.classifier.fc(self.extractor.forward(x, TAU)[0]))

    def logits(self, x):
        return self.classifier(self.extractor.forward(x, TAU)[0])


def _cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _in_batches(function, x):
    with torch.no_grad():
        return torch.cat([function(x[i:i + EVALUATION_BATCH]).float() for i in range(0, x.shape[0], EVALUATION_BATCH)], dim=0)


def train(x_train, y_train, x_val, y_val, n_classes, seed, device):
    module, main = _load()
    dev = torch.device(device)
    channels = x_train.shape[1]
    set_seed(seed)
    x1, y1 = torch.from_numpy(expand(x_train)).to(dev), torch.from_numpy(y_train).to(dev)
    xv, yv = torch.from_numpy(expand(x_val)).to(dev), torch.from_numpy(y_val).to(dev)
    augmentation = module.RandMix(NOISE, in_ch=channels).to(dev)
    with torch.no_grad():
        x2 = augmentation(x1)
        # scale to the range of the source data (the public code uses the target data)
        low1, high1, low2, high2 = x1.min(), x1.max(), x2.min(), x2.max()
        x2 = (x2 - low2) / (high2 - low2) * (high1 - low1) + low1
    extractor = module.CNN(n_classes, in_ch=channels).to(dev)
    projector = module.Projector().to(dev)
    classifier = module.Classifier(n_classes).to(dev)
    classifier_ad = module.Classifier_ad(n_classes).to(dev)
    classifier_all = module.Classifier_all(n_classes).to(dev)
    masker = module.Masker().to(dev)
    best = {"key": None, "epoch": 0, "state": None}

    def epoch_end(epoch, *_):
        extractor.eval()
        classifier_ad.eval()
        scores = _in_batches(lambda x: classifier_ad(extractor.forward(x, TAU)[0]), xv)
        predicted = torch.max(torch.softmax(scores, 1), 1)[1].cpu().numpy().astype(np.int64)
        f1 = float(f1_score(y_val, predicted, average="macro", zero_division=0))
        # equal macro-F1: lower loss
        key = (f1, -float(F.cross_entropy(scores, yv).item()))
        if best["key"] is None or key > best["key"]:
            best.update(key=key, epoch=epoch + 1, state=(_cpu_state(extractor), _cpu_state(classifier_ad)))

    main.train_loop(x1, y1, x2, y1, extractor, projector, classifier, classifier_ad, classifier_all, masker, epoch=EPOCHS, lr=LEARNING_RATE,
                    weight_decay=WEIGHT_DECAY, tau=TAU, T1=T1, BatchSize=BATCH_SIZE, mask_free_until=LAST_EPOCH_WITHOUT_MASK, device=dev,
                    epoch_end=epoch_end)
    extractor.load_state_dict(best["state"][0])
    classifier_ad.load_state_dict(best["state"][1])
    return Model(extractor, classifier_ad), {"best_epoch": best["epoch"], "last_epoch": EPOCHS, "best_validation_f1": best["key"][0]}


def embed(model, x):
    dev = next(model.extractor.parameters()).device
    return _in_batches(model.embed, torch.from_numpy(expand(x)).to(dev))


def last_layer(model):
    return model.classifier.out
