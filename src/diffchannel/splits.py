"""Training, validation, support and query files (Sections III-D and IV-B)."""
# Keep the order of the random draws, otherwise a seed no longer gives the files and segments of the paper.
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TargetSet:
    name: str  # CWRU: defect size of the query file
    x_query: np.ndarray
    y_query: np.ndarray
    query_files: list  # one per class, in label order
    support: dict = field(default_factory=dict)  # shots -> (x, y)


SUPPORT_SEED_OFFSET = 17 * 1165452868  # part of the seed for the support segments


def _draw_support(y, files, k, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(int(y.max()) + 1):
        index = np.where(y == label)[0].copy()
        rng.shuffle(index)
        by_file = {}
        for i in index:
            by_file.setdefault(str(files[i]), []).append(int(i))
        names = sorted(by_file)
        for name in names:
            rng.shuffle(by_file[name])
        chosen, position = [], {name: 0 for name in names}
        # take from the files in turn
        while len(chosen) < k:
            order = names.copy()
            rng.shuffle(order)
            for name in order:
                if position[name] < len(by_file[name]):
                    chosen.append(by_file[name][position[name]])
                    position[name] += 1
                    if len(chosen) >= k:
                        break
        selected.append(np.array(chosen, dtype=np.int64))
    return np.concatenate(selected)


def _source_random(store, source, seed):
    cfg = store.cfg
    records = store.records_of(source, "source")
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": []}
    for cls in cfg["split_class_order"]:
        names = records[records["class"] == cls].index.tolist()
        shuffled = list(names)
        rng.shuffle(shuffled)
        for name in names:  # the first shuffled file is the validation file
            parts["val" if name == shuffled[0] else "train"].append((name, cfg["classes"].index(cls)))
    return {k: _stack(store, v, source) for k, v in parts.items()}


def _stack(store, items, source):
    x = [store.features(name, source) for name, _ in items]
    y = [np.full(len(a), label, dtype=np.int64) for a, (_, label) in zip(x, items)]
    return np.concatenate(x).astype(np.float32), np.concatenate(y)


def _target_random(store, source, target, seed):
    cfg = store.cfg
    records = store.records_of(target, "target")
    rng = np.random.default_rng(seed + 777)
    candidates, query = {}, {}
    for cls in cfg["split_class_order"]:
        names = records[records["class"] == cls].index.tolist()
        shuffled = list(names)
        rng.shuffle(shuffled)
        chosen = set(shuffled[:min(cfg["max_support_files"], len(names) - 1)])
        pool = np.concatenate([store.features(n, source) for n in names if n in chosen])
        files = np.concatenate([[n] * len(store.rows[n]) for n in names if n in chosen])
        order = np.arange(len(pool))
        rng.shuffle(order)
        candidates[cls] = (pool[order], files[order])
        query[cls] = [n for n in names if n not in chosen]
    x_query, y_query = _stack(store, [(n, i) for i, cls in enumerate(cfg["classes"]) for n in query[cls]], source)
    files = [store.records.at[n, "file"] for cls in cfg["classes"] for n in query[cls]]
    if len(files) != len(cfg["classes"]):
        raise ValueError("one query file per class is expected")
    out = TargetSet("", x_query, y_query, files)
    for k in range(1, cfg["max_shots"] + 1):  # k-shot = first k segments of one random order
        x, f = (np.concatenate([candidates[cls][i][:k] for cls in cfg["classes"]]) for i in range(2))
        y = np.repeat(np.arange(len(cfg["classes"]), dtype=np.int64), k)
        # only reorders the k segments of each class, but the order affects the rounding of the mean
        index = _draw_support(y, f, k, seed + 3000 + 100 * k + SUPPORT_SEED_OFFSET)
        out.support[k] = (x[index], y[index])
    return [out]


def _cwru_pool(store, names, label, source, seed):
    xs, files = [], []
    for name in names:
        x = store.features(name, source)
        # random order per file, set by the seed and order_seed
        order = np.arange(len(x))
        np.random.default_rng((seed + 11 * int(store.records.at[name, "order_seed"])) & 0xFFFFFFFF).shuffle(order)
        xs.append(x[order])
        files += [name] * len(order)
    return np.concatenate(xs), np.full(len(files), label, dtype=np.int64), np.array(files, dtype=object)


def _cwru_names(store, domain, cls):
    r = store.records[(store.records["domain"] == domain) & (store.records["class"] == cls)]
    return {size: name for size, name in zip(r["defect_in"], r.index)}


def _source_cwru(store, source, seed, shuffled):
    cfg = store.cfg
    items = {"train": [], "val": []}
    for label, cls in enumerate(cfg["classes"]):
        names = _cwru_names(store, source, cls)
        items["train"].append(([names[s] for s in cfg["training_defects_in"]], label, seed))
        items["val"].append(([names[cfg["validation_defect_in"]]], label, seed + 999))
    if not shuffled:
        return {k: _stack(store, [(n, label) for names, label, _ in v for n in names], source) for k, v in items.items()}
    out = {}
    for k, v in items.items():
        pools = [_cwru_pool(store, names, label, source, s) for names, label, s in v]
        out[k] = (np.concatenate([p[0] for p in pools]).astype(np.float32), np.concatenate([p[1] for p in pools]))
    return out


def _target_cwru(store, source, target, seed):
    cfg = store.cfg
    sizes = sorted({f["defect_in"] for f in cfg["files"]})
    out = []
    for q, size in enumerate(sizes):  # each defect size is the query file once
        query, support, files = [], [], []
        for label, cls in enumerate(cfg["classes"]):
            names = _cwru_names(store, target, cls)
            query.append(_cwru_pool(store, [names[size]], label, source, seed + 1000 + q))
            support.append(_cwru_pool(store, [names[s] for s in sizes if s != size], label, source, seed + 2000 + q))
            files.append(names[size])
        x_s, y_s, f_s = (np.concatenate([p[i] for p in support]) for i in range(3))
        t = TargetSet(size, np.concatenate([p[0] for p in query]).astype(np.float32), np.concatenate([p[1] for p in query]), files)
        for k in range(1, cfg["max_shots"] + 1):
            index = _draw_support(y_s, f_s, k, seed + 3000 + q + 100 * k + SUPPORT_SEED_OFFSET)
            t.support[k] = (x_s[index].astype(np.float32), y_s[index])
        out.append(t)
    return out


def source_sets(store, source, seed, shuffled=True):
    """Training and validation segments, {"train": (x, y), "val": (x, y)}."""
    if store.cfg["name"] == "cwru":
        # ProtoNet and NCC were run with shuffled segments, ResNet18-ERM and DDDG in time order
        return _source_cwru(store, source, seed, shuffled)
    return _source_random(store, source, seed)


def target_sets(store, source, target, seed):
    if store.cfg["name"] == "cwru":
        return _target_cwru(store, source, target, seed)
    return _target_random(store, source, target, seed)
