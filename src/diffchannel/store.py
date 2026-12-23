"""Prepared band energies and lower limits."""
import json
import os

import numpy as np
import pandas as pd

from .config import work_dir
from .limits import lower_limits_from_files, lower_limits_from_speed_bins
from .prepare import speed_bins


def _check_file_split(cfg, file_split):
    if file_split not in cfg["file_splits"]:
        raise ValueError(f"unknown file split {file_split!r}; choose from {list(cfg['file_splits'])}")


def compute_lower_limits(cfg, work, file_split="main"):
    _check_file_split(cfg, file_split)
    z = np.load(os.path.join(work_dir(work, cfg["name"]), "normal_psd.npz"))
    if cfg["name"] != "kaist":
        spectra = [{"domain": int(d), "rotation_hz": float(r), "f": z["f"], "psd": p} for d, r, p in zip(z["domain"], z["rotation_hz"], z["psd"])]
        return lower_limits_from_files(cfg, spectra)
    # KAIST: only the source files of this file split
    source_file = ~np.isin(z["file_index"], cfg["file_splits"][file_split])
    bins, spectra = speed_bins(cfg), {}
    for domain in cfg["domains"]:
        rows = source_file & (z["domain"] == domain)
        n = int(z["n"][rows].sum())
        spectra[domain] = {"center_hz": bins[domain][0] / 60.0, "f": z["f"], "psd": z["psd_sum"][rows].sum(axis=0) / n,
                           "psd_order": z["psd_order_sum"][rows].sum(axis=0) / n}
    return lower_limits_from_speed_bins(cfg, spectra, {d: v[1] for d, v in bins.items()})


def limits_path(work, dataset, file_split):
    return os.path.join(work_dir(work, dataset), f"lower_limits_{file_split}.json")


class Store:
    """Band energies of one dataset and one file split."""

    def __init__(self, cfg, work, file_split="main"):
        _check_file_split(cfg, file_split)
        folder = work_dir(work, cfg["name"])
        self.cfg, self.file_split = cfg, file_split
        with np.load(os.path.join(folder, "bands.npz")) as z:
            self.db = z["db"]
        table = pd.read_csv(os.path.join(folder, "segments.csv"), dtype={"defect_in": str})
        table["row"] = np.arange(len(table))
        self.table = table
        path = limits_path(work, cfg["name"], file_split)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} was not found; run scripts/02_lower_limits.py first")
        with open(path, encoding="utf-8") as fh:
            self.lower_limit = {int(k): int(v) for k, v in json.load(fh)["lower_limit_hz"].items()}
        self.rows = {r: g.sort_values("segment")["row"].to_numpy() for r, g in table.groupby("record")}
        order = {c: i for i, c in enumerate(cfg["classes"])}
        columns = ["record", "class", "domain", "file"] + [c for c in ("file_index", "defect_in", "order_seed") if c in table.columns]
        records = table.drop_duplicates("record")[columns].assign(label=lambda d: d["class"].map(order))
        # the random splits depend on this order
        self.records = records.sort_values(["label", "domain", "record"], kind="mergesort").set_index("record", drop=False)

    def first_band(self, source):
        return self.lower_limit[source] // int(self.cfg["bandwidth_hz"])

    def features(self, record, source):
        return self.db[self.rows[record]][:, :, self.first_band(source):]  # without the bands below the lower limit

    def records_of(self, domain, role):
        r = self.records[self.records["domain"] == domain]
        target_files = self.cfg["file_splits"][self.file_split]
        if target_files:  # KAIST only
            is_target = r["file_index"].isin(target_files)
            r = r[is_target] if role == "target" else r[~is_target]
        return r
