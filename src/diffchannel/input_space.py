"""Change of the inputs between two domains."""
import numpy as np
import pandas as pd

from .config import pairs_of
from .inputs import InputBuilder
from .ncc import class_centroids
from .splits import source_sets, target_sets


def channel_means(store, domain, role, cls):
    r = store.records_of(domain, role)
    x = np.concatenate([store.db[store.rows[name]] for name in r[r["class"] == cls].index]).astype(np.float64)
    return {"DE": x[:, 0].mean(axis=0), "NDE": x[:, 1].mean(axis=0), "DE-NDE": (x[:, 0] - x[:, 1]).mean(axis=0)}


def band_change(store):
    """Mean absolute change in dB for each pair and class."""
    rows = []
    for source, target in pairs_of(store.cfg):
        k = store.first_band(source)  # bands from k on are used in the input
        for cls in store.cfg["classes"]:
            a, b = channel_means(store, source, "source", cls), channel_means(store, target, "target", cls)
            row = {"source": source, "target": target, "class": cls}
            for channel in a:
                d = np.abs(b[channel] - a[channel])
                row[channel], row[f"{channel} below the lower limit"] = d[k:].mean(), d[:k].mean()
            row["difference channel is smallest"] = row["DE-NDE"] < min(row["DE"], row["NDE"])
            rows.append(row)
    return pd.DataFrame(rows)


def _distances(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2))


def centroid_distances(store, inputs=("DE", "DE-NDE")):
    cfg, n, rows = store.cfg, len(store.cfg["classes"]), []
    for source in cfg["domains"]:
        for seed in cfg["seeds"]:
            x_train, y_train = source_sets(store, source, seed)["train"]
            build = InputBuilder(x_train)
            reference = {i: class_centroids(build(x_train, i), y_train, n) for i in inputs}
            for _, target in pairs_of(cfg, source):
                for t in target_sets(store, source, target, seed):
                    for i in inputs:
                        between = _distances(class_centroids(build(t.x_query, i), t.y_query, n), reference[i])
                        within = _distances(reference[i], reference[i])
                        row = {"source": source, "target": target, "seed": seed, "query_set": t.name, "input": i,
                               "inter-domain distance": np.diag(between).mean(), "match rate": np.mean(between.argmin(axis=1) == np.arange(n))}
                        for a in range(n):
                            for b in range(a + 1, n):
                                row[f"{cfg['classes'][a]}-{cfg['classes'][b]}"] = within[a, b]
                        rows.append(row)
    return pd.DataFrame(rows)
