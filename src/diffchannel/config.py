"""Settings and paths."""
import os
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = ("inhouse", "kaist", "mafaulda", "cwru")
MODELS = ("protonet", "ncc", "resnet18_erm", "dddg")
MODEL_TITLES = {"protonet": "ProtoNet", "ncc": "Nearest centroid classifier", "resnet18_erm": "ResNet18-ERM", "dddg": "DDDG"}
INPUT_TITLES = {"DE": "DE", "NDE": "NDE", "DE-NDE": "DE-NDE", "DE_NDE": "(DE, NDE)", "DE_DE-NDE": "(DE, DE-NDE)"}


def _read(name):
    with open(os.path.join(ROOT, "configs", f"{name}.toml"), "rb") as fh:
        return tomllib.load(fh)


def load_config(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    cfg = _read("common")
    cfg.update(_read(dataset))  # the dataset file overrides common.toml
    cfg.setdefault("file_splits", {"main": []})
    fs = cfg["sampling_rate_hz"]
    cfg["segment_length"] = int(round(cfg["segment_s"] * fs))
    cfg["hop_length"] = int(round(cfg["segment_length"] * (1.0 - cfg["overlap"])))
    return cfg


def pairs_of(cfg, source=None):
    return [(s, t) for s in cfg["domains"] for t in cfg["domains"] if s != t and (source is None or s == source)]


def work_dir(work, dataset):
    return os.path.join(work, dataset)


def unit_path(results, dataset, file_split, model, input_name, source, seed):
    return os.path.join(results, dataset, file_split, model, f"{input_name}__{source}__s{seed}.csv")
