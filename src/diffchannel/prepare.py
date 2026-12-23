"""Raw signals to log band energies, segment table and normal-class PSDs."""
import csv
import glob
import math
import os

import numpy as np
import pandas as pd
import scipy.io
import scipy.signal

from . import order_tracking
from .bands import band_edges, cut_segments, log_band_energy, psd, segment_starts

COLUMNS = ["class", "domain", "record", "file", "segment"]


class _Collector:
    def __init__(self, cfg):
        self.lo, self.hi = band_edges(cfg["upper_limit_hz"], cfg["bandwidth_hz"])
        self.precision = np.dtype(cfg["psd_precision"])
        self.db, self.rows = [], []

    def add(self, f, p_sensors, rows):
        self.db.append(np.stack([log_band_energy(p.astype(self.precision), f, self.lo, self.hi).astype(np.float32) for p in p_sensors], axis=1))
        self.rows += rows

    def save(self, out_dir, extra_columns=()):
        os.makedirs(out_dir, exist_ok=True)
        # db is [segments, DE/NDE, bands] in dB and still has the bands below the lower limit
        np.savez_compressed(os.path.join(out_dir, "bands.npz"), db=np.concatenate(self.db), band_lo=self.lo, band_hi=self.hi)
        table = pd.DataFrame(self.rows)[COLUMNS + list(extra_columns)]
        table.to_csv(os.path.join(out_dir, "segments.csv"), index=False)
        return table


def _save_normal_psd(out_dir, items):
    np.savez_compressed(os.path.join(out_dir, "normal_psd.npz"), f=items[0]["f"],
                        domain=np.array([s["domain"] for s in items]), file_name=np.array([s["file"] for s in items]),
                        rotation_hz=np.array([s["rotation_hz"] for s in items], dtype=np.float64),
                        psd=np.stack([s["psd"] for s in items]))


def prepare_inhouse(cfg, raw_dirs, out_dir):
    raw = raw_dirs[0]
    names = {v: k for k, v in cfg["class_names"].items()}
    with open(os.path.join(raw, "files.csv"), encoding="utf-8", newline="") as fh:
        files = list(csv.DictReader(fh))
    fs, length, hop = cfg["sampling_rate_hz"], cfg["segment_length"], cfg["hop_length"]
    trim = int(round(cfg["trim_s"] * fs))
    out, normal = _Collector(cfg), []
    order = {c: i for i, c in enumerate(cfg["classes"])}
    files.sort(key=lambda r: (order[names[r["class"]]], int(r["nominal_speed_rpm"]), int(r["measurement"])))
    for r in files:
        cls, speed = names[r["class"]], int(r["nominal_speed_rpm"])
        with np.load(os.path.join(raw, r["file"])) as z:
            if float(z["sampling_rate_hz"]) != fs:
                raise ValueError(f"{r['file']}: sampling rate {float(z['sampling_rate_hz'])} Hz")
            signals = [z["de"].astype(np.float64), z["nde"].astype(np.float64)]
        # 3 s cut at both ends
        signals = [x[trim:len(x) - trim] for x in signals]
        starts = segment_starts(len(signals[0]), length, hop)
        record = f"{cls}_{speed}_{r['measurement']}"
        spectra = []
        for x in signals:
            f, p = psd(cut_segments(x, starts, length), fs)
            spectra.append(p)
        out.add(f, spectra, [{"class": cls, "domain": speed, "record": record, "file": record, "segment": k} for k in range(len(starts))])
        if cls == "N":
            normal.append({"domain": speed, "file": record, "rotation_hz": speed / 60.0, "f": f, "psd": np.stack([p.mean(axis=0) for p in spectra])})
        print(f"{r['file']}: {len(starts)} segments", flush=True)
    table = out.save(out_dir)
    _save_normal_psd(out_dir, normal)
    return table


def mafaulda_files(cfg, raw):
    b = cfg["speed_bins"]
    listing = {}
    for cls, folder in cfg["class_names"].items():
        paths = glob.glob(os.path.join(raw, *folder.split("/"), "*.csv"))
        listing[cls] = sorted((float(os.path.basename(p)[:-4]), p) for p in paths)
        if not listing[cls]:
            raise FileNotFoundError(f"no csv files in {os.path.join(raw, folder)}")
    bins = {}
    for domain in cfg["domains"]:
        low, high = b["normal_files_hz"][str(domain)]
        bins[domain] = (low - b["margin_hz"], min(high + b["margin_hz"], b["highest_frequency_hz"]), 0.5 * (low + high), (low, high))
    tol = 1e-9
    chosen, used = [], set()
    for domain, (low, high, center, normal_pair) in bins.items():
        for cls in cfg["classes"]:
            if cls == "N":
                files = [x for x in listing[cls] if min(abs(x[0] - v) for v in normal_pair) < 1e-6]
            else:
                files = [x for x in listing[cls] if low - tol <= x[0] <= high + tol]
            if len(files) < 2:
                # the split needs two files, take the unused one nearest to the center speed
                spare = [x for x in listing[cls] if x not in files and x[1] not in used
                         and not any(v[0] - tol <= x[0] <= v[1] + tol for v in bins.values())]
                files += sorted(spare, key=lambda x: (abs(x[0] - center), x[0]))[:2 - len(files)]
            if len(files) < 2:
                raise ValueError(f"speed bin {domain}, class {cls}: fewer than two files")
            used |= {x[1] for x in files}
            chosen += [(domain, cls, hz, path) for hz, path in sorted(files)]
    return chosen


def prepare_mafaulda(cfg, raw_dirs, out_dir):
    fs, length = cfg["sampling_rate_hz"], cfg["segment_length"]
    starts = cfg["hop_length"] * np.arange(cfg["segments_per_file"], dtype=np.int64)
    out, normal = _Collector(cfg), []
    for domain, cls, hz, path in mafaulda_files(cfg, raw_dirs[0]):
        columns = [cfg["de_column"], cfg["nde_column"]]
        x = pd.read_csv(path, header=None, usecols=columns, dtype=np.float64)[columns].to_numpy()
        if len(x) != cfg["samples_per_file"]:
            raise ValueError(f"{path}: {len(x)} samples")
        file = f"{cls}_{os.path.basename(path)[:-4]}"
        spectra = []
        for c in range(2):
            f, p = psd(cut_segments(x[:, c], starts, length), fs)
            spectra.append(p)
        out.add(f, spectra, [{"class": cls, "domain": domain, "record": f"{cls}_{domain}_{os.path.basename(path)[:-4]}", "file": file, "segment": k}
                             for k in range(len(starts))])
        if cls == "N":
            normal.append({"domain": domain, "file": file, "rotation_hz": hz, "f": f, "psd": np.stack([p.mean(axis=0) for p in spectra])})
        print(f"speed bin {domain}: {cls} {hz} Hz", flush=True)
    table = out.save(out_dir)
    _save_normal_psd(out_dir, normal)
    return table


def _read_mat(path, number):
    m = scipy.io.loadmat(path)
    return [np.asarray(m[f"X{number:03d}_{side}_time"], dtype=np.float64).ravel() for side in ("DE", "FE")]


def _find_mat(raw_dirs, number):
    for raw in raw_dirs:
        hits = glob.glob(os.path.join(raw, "**", f"{number}.mat"), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{number}.mat was not found in {raw_dirs}")


def prepare_cwru(cfg, raw_dirs, out_dir):
    fs, length, hop = cfg["sampling_rate_hz"], cfg["segment_length"], cfg["hop_length"]
    out = _Collector(cfg)
    order = {c: i for i, c in enumerate(cfg["classes"])}
    for r in sorted(cfg["files"], key=lambda r: (order[r["class"]], r["speed"], r["defect_in"])):
        signals = _read_mat(_find_mat(raw_dirs, r["number"]), r["number"])
        n = min(len(x) for x in signals)
        if n != r["samples"]:
            raise ValueError(f"{r['number']}.mat has {n} samples, expected {r['samples']}")
        starts = segment_starts(n, length, hop)
        spectra = []
        for x in signals:
            f, p = psd(cut_segments(x[:n], starts, length), fs)
            spectra.append(p)
        record = f"{r['speed']}_{r['defect_in']}_{r['class']}"
        out.add(f, spectra, [{"class": r["class"], "domain": r["speed"], "record": record, "file": record, "segment": k,
                              "defect_in": r["defect_in"], "order_seed": r["order_seed"]} for k in range(len(starts))])
    table = out.save(out_dir, ["defect_in", "order_seed"])
    # normal data, 48 kHz to 12 kHz
    nc = cfg["normal"]
    ratio = nc["sampling_rate_hz"] // fs
    beta = 0.1102 * (nc["filter_attenuation_db"] - 8.7)
    fir = scipy.signal.firwin(nc["filter_taps"], nc["filter_cutoff_hz"], window=("kaiser", beta), fs=float(nc["sampling_rate_hz"]))
    normal = []
    for speed in cfg["domains"]:
        number = nc["numbers"][str(speed)]
        signals = _read_mat(_find_mat(raw_dirs, number), number)
        n = min(len(x) for x in signals)
        spectra = []
        for x in signals:
            x = x[:n]
            y = scipy.signal.resample_poly(x - x.mean(), 1, ratio, window=fir)
            f, p = psd(cut_segments(y, segment_starts(len(y), length, hop), length), fs)
            spectra.append(p.mean(axis=0))
        normal.append({"domain": speed, "file": f"{number}.mat", "rotation_hz": speed / 60.0, "f": f, "psd": np.stack(spectra)})
    _save_normal_psd(out_dir, normal)
    return table


def speed_bins(cfg):
    b = cfg["speed_bins"]
    top, ratio = b["highest_center_rpm"], b["ratio"]
    # the bin at 1632 rpm is replaced by two close ones
    replaced, root = top / ratio ** 2, math.sqrt(b["close_pair_ratio"])
    wide, narrow = b["half_width"], b["half_width_close_pair"]
    # name: (center in rpm, relative half width)
    return {1360: (top / ratio ** 3, wide), 1596: (replaced / root, narrow), 1668: (replaced * root, narrow),
            1958: (top / ratio, wide), 2350: (top, wide)}


def _find_kaist(raw_dirs, stem):
    for ext in (".npy", ".csv"):
        for raw in raw_dirs:
            hits = glob.glob(os.path.join(raw, "**", stem + ext), recursive=True)
            if hits:
                return hits[0]
    raise FileNotFoundError(f"{stem}.csv was not found in {raw_dirs}")


def _read_kaist_vibration(cfg, raw_dirs, cls, index):
    path = _find_kaist(raw_dirs, f"vibration_{cls}_{index}")
    if path.endswith(".npy"):
        x = np.load(path, mmap_mode="r")
    else:
        x = pd.read_csv(path, dtype=np.float64)[cfg["channels"]].to_numpy()
    if x.shape != (cfg["samples_per_file"], len(cfg["channels"])):
        raise ValueError(f"{path}: shape {x.shape}")
    return x


def _alignment_scores(power, f, frame_times, record_t, record_rpm, order, offsets):
    df = f[1] - f[0]
    scores = np.full(len(offsets), np.nan)
    for i, offset in enumerate(offsets):
        rpm = np.interp(frame_times + offset, record_t, record_rpm, left=np.nan, right=np.nan)
        fe = order * rpm / 60.0
        frames = np.flatnonzero(np.isfinite(fe) & (fe > 8) & (fe < 1400))
        if frames.size == 0:
            continue
        fc = fe[frames]
        w0, w1 = np.ceil(0.98 * fc / df - 1e-9).astype(int), np.floor(1.02 * fc / df + 1e-9).astype(int)
        n0, n1 = np.ceil(0.88 * fc / df - 1e-9).astype(int), np.floor(1.12 * fc / df + 1e-9).astype(int)
        n_window = w1 - w0 + 1
        good = (n_window >= 1) & ((n1 - n0 + 1) - n_window >= 3)
        if not good.any():
            continue
        frames, w0, w1, n0, n1 = frames[good], w0[good], w1[good], n0[good], n1[good]
        index = w0[:, None] + np.arange(int((w1 - w0 + 1).max()))[None, :]
        inside = index <= w1[:, None]
        values = power[np.clip(index, 0, power.shape[0] - 1), frames[:, None]]
        peak = np.where(inside, values, -np.inf).max(axis=1)
        index = n0[:, None] + np.arange(int((n1 - n0 + 1).max()))[None, :]
        around = (index <= n1[:, None]) & ~((index >= w0[:, None]) & (index <= w1[:, None]))
        values = np.where(around, power[np.clip(index, 0, power.shape[0] - 1), frames[:, None]], np.nan)
        # height of the harmonic above its surroundings
        scores[i] = float(np.mean(np.log10(peak / (np.nanmedian(values, axis=1) + 1e-30))))
    return scores


def kaist_time_offset(x, fs, record_t, record_rpm):
    """Offset in s between the speed record and the vibration: rpm(t) = record(t + offset)."""
    offsets = np.round(np.arange(-3.0, 3.0001, 0.05), 4)
    n = int(round(0.5 * fs))
    f, t, z = scipy.signal.stft(x, fs=fs, window="hann", nperseg=n, noverlap=n - int(round(0.1 * fs)), boundary=None, padded=False)
    keep = f <= 1500
    power = np.abs(z[keep]) ** 2
    total = np.zeros(len(offsets))
    # the right offset puts the first two harmonics on the peaks of the spectrogram
    for order in (1.0, 2.0):
        s = _alignment_scores(power, f[keep], t, record_t, record_rpm, order, offsets)
        total += s - np.nanmedian(s)
    # no clear maximum: keep 0
    best = int(np.nanargmax(total))
    return float(offsets[best]) if total[best] >= 0.3 else 0.0


def kaist_segments(cfg, offset, record_t, record_rpm):
    b, fs = cfg["speed_bins"], float(cfg["sampling_rate_hz"])
    length = cfg["segment_length"]
    starts = segment_starts(cfg["samples_per_file"], length, cfg["hop_length"])
    t0 = starts / fs
    duration = length / fs
    times = t0[:, None] + (np.arange(128) / 128.0 * duration)[None, :]
    rpm = np.interp(times + offset, record_t, record_rpm, left=np.nan, right=np.nan)
    usable = ~np.isnan(rpm).any(axis=1)
    rpm = np.where(usable[:, None], rpm, 0.0)
    mean, change = rpm.mean(axis=1), rpm.max(axis=1) - rpm.min(axis=1)
    # gaps in the speed record: drop the segments that touch one
    for i in np.flatnonzero(np.diff(record_t) > b["max_record_gap_s"]):
        usable &= ~((t0 - 0.1 + offset < record_t[i + 1]) & (t0 + duration + 0.1 + offset > record_t[i]))
    # 0 = segment not used
    label = np.zeros(len(starts), dtype=np.int64)
    for name, (center, half) in speed_bins(cfg).items():
        inside = (mean >= center * (1.0 - half)) & (mean <= center * (1.0 + half)) & (change <= b["max_change"] * center)
        label[usable & inside] = name
    return starts, label


def prepare_kaist(cfg, raw_dirs, out_dir):
    fs, length = cfg["sampling_rate_hz"], cfg["segment_length"]
    ch = cfg["channels"]
    sensors = [ch.index(cfg["de_channel"]), ch.index(cfg["nde_channel"])]
    bins = speed_bins(cfg)
    n_order = int(round((cfg["upper_limit_hz"] + 440) / 2.0)) + 1  # 0 to 10440 Hz, 2 Hz spacing
    margin = order_tracking.MARGIN
    out, sums, offsets = _Collector(cfg), {}, []
    for cls in cfg["classes"]:
        for index in range(cfg["files_per_class"]):
            name = f"{cfg['class_names'][cls]}_{index}"
            record = pd.read_csv(_find_kaist(raw_dirs, f"rpm_{name}"))
            record_t, record_rpm = record["time"].to_numpy(np.float64), record["rpm"].to_numpy(np.float64)
            x = _read_kaist_vibration(cfg, raw_dirs, cfg["class_names"][cls], index)
            offset = kaist_time_offset(np.asarray(x[:, ch.index(cfg["alignment_channel"])]), fs, record_t, record_rpm)
            offsets.append({"file": name, "offset_s": offset})
            starts, label = kaist_segments(cfg, offset, record_t, record_rpm)
            use = np.flatnonzero(label > 0)
            spectra = []
            for c in sensors:
                f, p = psd(cut_segments(x[:, c], starts[use], length), fs)
                spectra.append(p)
            rows = [{"class": cls, "domain": int(label[k]), "record": f"{cls}_{label[k]}_f{index}", "file": f"{cls}_f{index}", "segment": int(k),
                     "file_index": index} for k in use]
            out.add(f, spectra, rows)
            print(f"{name}: time offset {offset:+.2f} s, {len(use)} segments", flush=True)
            if cls != "N":
                continue
            for i, k in enumerate(use):
                domain = int(label[k])
                first, last = starts[k] - margin, starts[k] + length + margin
                t = np.arange(first, last, dtype=np.float64) / fs
                rotation = np.interp(t + offset, record_t, record_rpm, left=np.nan, right=np.nan) / 60.0
                if not np.all(np.isfinite(rotation)):
                    continue
                before, after = max(0, -first), max(0, last - len(x))
                piece = np.pad(np.asarray(x[max(first, 0):min(last, len(x))], dtype=np.float64), ((before, after), (0, 0)), mode="reflect")
                tracked = order_tracking.order_spectra(piece, t, rotation, fs, length, bins[domain][0] / 60.0, 2.0, n_order, sensors)
                # sums per file, the source files differ between the file splits
                e = sums.setdefault((index, domain), {"n": 0, "psd": np.zeros((2, n_order)), "psd_order": np.zeros((2, n_order))})
                e["n"] += 1
                e["psd"] += np.stack([p[i, :n_order] for p in spectra])
                e["psd_order"] += tracked
            print(f"{name}: order tracking finished", flush=True)
    table = out.save(out_dir, ["file_index"])
    pd.DataFrame(offsets).to_csv(os.path.join(out_dir, "time_offsets.csv"), index=False)
    keys = sorted(sums)
    np.savez_compressed(os.path.join(out_dir, "normal_psd.npz"), f=np.arange(n_order) * 2.0, file_index=np.array([k[0] for k in keys]),
                        domain=np.array([k[1] for k in keys]), n=np.array([sums[k]["n"] for k in keys]),
                        psd_sum=np.stack([sums[k]["psd"] for k in keys]), psd_order_sum=np.stack([sums[k]["psd_order"] for k in keys]))
    return table


PREPARE = {"inhouse": prepare_inhouse, "kaist": prepare_kaist, "mafaulda": prepare_mafaulda, "cwru": prepare_cwru}
