"""Scores, bootstrap intervals, effect sizes and paired t-tests."""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

DIFFERENCE = "DE-NDE"


def load_scores(results, dataset, model, file_split="main"):
    files = sorted(glob.glob(os.path.join(results, dataset, file_split, model, "*__s*.csv")))
    if not files:
        return None
    return pd.concat([pd.read_csv(f, dtype={"query_set": str, "confusion": str, "query_files": str}) for f in files], ignore_index=True)


def by_pair_and_seed(rows, input_name, shot):
    r = rows[(rows["input"] == input_name) & (rows["shot"] == shot)]
    # CWRU: also averaged over the three defect sizes of the query file
    return r.groupby(["source", "target", "seed"])["macro_f1"].mean()


def score(rows, input_name, shot):
    s = by_pair_and_seed(rows, input_name, shot)
    return float(s.groupby(level=["source", "target"]).mean().mean()) if len(s) else float("nan")


def best_raw_input(cfg, tables, shot=0):
    means = {i: float(np.mean([score(t, i, shot) for t in tables])) for i in cfg["raw_inputs"]}
    return max(cfg["raw_inputs"], key=lambda i: means[i])


def paired_by_pair(rows, a, b, shot=0):
    both = pd.concat([by_pair_and_seed(rows, a, shot).rename("a"), by_pair_and_seed(rows, b, shot).rename("b")], axis=1, join="inner").dropna()
    both["difference"] = both["a"] - both["b"]
    return both.groupby(level=["source", "target"]).mean()


def bootstrap_interval(difference, seed, resamples):
    """95% interval of the mean difference; resamples the domains, not the pairs."""
    pairs = list(difference.index)
    domains = sorted({d for p in pairs for d in p})
    index = {d: i for i, d in enumerate(domains)}
    s, t = np.array([index[p[0]] for p in pairs]), np.array([index[p[1]] for p in pairs])
    values = difference.to_numpy(float)
    rng = np.random.default_rng(seed)
    count = np.empty((resamples, len(domains)))
    for b in range(resamples):
        count[b] = np.bincount(rng.integers(0, len(domains), len(domains)), minlength=len(domains))
    weight = count[:, s] * count[:, t]
    total = weight.sum(axis=1)
    # a resample that contains one domain only has no pairs
    means = (weight[total > 0] * values).sum(axis=1) / total[total > 0]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def hedges_gav(a, b):
    n = len(a)
    correction = 1 - 3 / (4 * (n - 1) - 1)
    return float(correction * (a.mean() - b.mean()) / ((a.std(ddof=1) + b.std(ddof=1)) / 2))


def recalls(rows, n_classes):
    m = np.array([[float(v) for v in c.split()] for c in rows["confusion"]]).reshape(-1, n_classes, n_classes)
    return np.diagonal(m, axis1=1, axis2=2) / m.sum(axis=2)


def file_differences(rows, a, b, n_classes, shot=0):
    """Recall of input a minus recall of input b for each query file."""
    key = ["source", "target", "seed", "query_set"]
    ra, rb = (rows[(rows["input"] == i) & (rows["shot"] == shot)].fillna({"query_set": ""}).sort_values(key).reset_index(drop=True) for i in (a, b))
    if not (ra[key].equals(rb[key]) and ra["query_files"].equals(rb["query_files"])):
        raise ValueError(f"the rows of {a} and {b} do not have the same pairs, seeds and query files")
    # a query file has one class, so column k belongs to the k-th file
    d = recalls(ra, n_classes) - recalls(rb, n_classes)
    files = np.array([f.split("|") for f in ra["query_files"]])
    return pd.Series(d.ravel()).groupby(files.ravel()).mean()


def paired_t_test(differences):
    t, p = sps.ttest_1samp(differences.to_numpy(float), 0.0)
    return {"files": len(differences), "t": float(t), "p": float(p)}


def holm(p_values):
    adjusted, running = {}, 0.0
    for i, key in enumerate(sorted(p_values, key=p_values.get)):
        running = max(running, min(1.0, (len(p_values) - i) * p_values[key]))
        adjusted[key] = running
    return adjusted
