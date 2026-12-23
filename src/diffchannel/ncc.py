"""Nearest centroid classifier."""
import numpy as np


def class_centroids(x, y, n_classes):
    v = x.reshape(len(x), -1).astype(np.float64)
    return np.stack([v[y == k].mean(axis=0) for k in range(n_classes)])


def predict(x_reference, y_reference, x_query, n_classes):
    q = x_query.reshape(len(x_query), -1).astype(np.float64)
    centroids = class_centroids(x_reference, y_reference, n_classes)
    squared = np.stack([((q - c) ** 2).sum(axis=1) for c in centroids], axis=1)
    return np.argmin(squared, axis=1).astype(np.int64)
