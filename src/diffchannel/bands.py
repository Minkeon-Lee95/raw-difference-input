"""Segments, PSD and log band energy."""
import numpy as np
from scipy.signal import welch


def segment_starts(n_samples, length, hop):
    return np.arange(0, n_samples - length + 1, hop, dtype=np.int64)


def cut_segments(x, starts, length):
    return np.asarray(x)[starts[:, None] + np.arange(length)[None, :]].astype(np.float64)


def psd(segments, fs):
    x = np.asarray(segments, dtype=np.float64)
    x = x - x.mean(axis=-1, keepdims=True)
    # one Hann window per segment, 2 Hz spacing for 0.5 s segments
    f, p = welch(x, fs=float(fs), window="hann", nperseg=x.shape[-1], noverlap=0, detrend=False,
                 return_onesided=True, scaling="density", axis=-1)
    return f, p


def band_edges(upper_hz, width_hz):
    lo = np.arange(0.0, float(upper_hz), float(width_hz))
    return lo, lo + float(width_hz)


def band_energy(p, f, lo, hi):
    p = np.atleast_2d(np.asarray(p, dtype=np.float64))
    df = float(f[1] - f[0])
    # each PSD value covers df around its frequency, so values on a band edge count half in each band
    a, b = f - 0.5 * df, f + 0.5 * df
    a[0] = max(a[0], f[0])
    b[-1] = min(b[-1], f[-1])
    overlap = np.clip(np.minimum(b[:, None], hi[None, :]) - np.maximum(a[:, None], lo[None, :]), 0.0, None)
    return (p * df) @ (overlap / (b - a)[:, None])


def log_band_energy(p, f, lo, hi):
    """Eq. (2), in dB."""
    energy = band_energy(p, f, lo, hi)
    if not np.all(energy > 0):
        raise ValueError("band energy is not positive")
    return 10.0 * np.log10(energy)
