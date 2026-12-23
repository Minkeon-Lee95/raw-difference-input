"""Lower limit of the bands from the normal-class files (Section II-B)."""
import math

import numpy as np
from scipy.ndimage import median_filter

from .bands import band_edges, band_energy


def criterion_db(bandwidth_hz, segment_s, variance_factor):
    """Right-hand side of Eq. (8), 1.704 dB with the settings of the paper."""
    n_independent = bandwidth_hz * segment_s / variance_factor
    sigma = 10.0 / math.log(10.0) / math.sqrt(n_independent)
    # sigma rounded to 0.852 dB as in the paper
    return 2.0 * round(sigma, 3)


def background(mean_psd, width, spacing):
    # median over a range as wide as the rotational frequency
    n_values = 2 * int(round(width / (2.0 * spacing))) + 1
    return median_filter(np.asarray(mean_psd, dtype=np.float64), size=n_values, mode="reflect")


def reduction_db(mean_psd, f, background_psd, lo, hi):
    # Eq. (7), never below 0 dB
    share = 1.0 - band_energy(background_psd, f, lo, hi)[0] / band_energy(mean_psd, f, lo, hi)[0]
    return -10.0 * np.log10(1.0 - np.maximum(0.0, share))


def contiguous_end(reductions, criterion, hi):
    # one row (sensor) above the criterion is enough
    exceeds = (np.asarray(reductions) > criterion).any(axis=0)
    end = 0.0
    for upper_edge, flag in zip(hi, exceeds):
        if not flag:
            break
        end = float(upper_edge)
    return end


def lower_limits_from_files(cfg, spectra):
    """Constant speed within a file: highest value over the normal-class files of a domain."""
    lo, hi = band_edges(cfg["upper_limit_hz"], cfg["bandwidth_hz"])
    crit = criterion_db(cfg["bandwidth_hz"], cfg["segment_s"], cfg["hann_variance_factor"])
    limits = {}
    for s in spectra:
        f = np.asarray(s["f"], dtype=np.float64)
        rows = [reduction_db(p, f, background(p, s["rotation_hz"], f[1] - f[0]), lo, hi) for p in s["psd"]]
        end = contiguous_end(rows, crit, hi)
        limits[s["domain"]] = max(limits.get(s["domain"], 0.0), end)
    return {d: int(limits[d]) for d in cfg["domains"]}


def lower_limits_from_speed_bins(cfg, spectra, half_widths):
    """KAIST, where the speed changes within a file."""
    lo, hi = band_edges(cfg["upper_limit_hz"], cfg["bandwidth_hz"])
    crit = criterion_db(cfg["bandwidth_hz"], cfg["segment_s"], cfg["hann_variance_factor"])
    width = float(cfg["bandwidth_hz"])
    limits = {}
    for domain in cfg["domains"]:
        s = spectra[domain]
        f = s["f"]
        rows = []
        # without and with order tracking
        for key in ("psd", "psd_order"):
            for p in s[key]:
                rows.append(reduction_db(p, f, background(p, s["center_hz"], f[1] - f[0]), lo, hi))
        # peaks reach (1 + half width) times their frequency at the center speed
        end = contiguous_end(rows, crit, hi) * (1.0 + half_widths[domain])
        limits[domain] = int(math.ceil(round(end, 6) / width) * width)
    return limits
